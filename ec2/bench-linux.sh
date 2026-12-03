#!/usr/bin/env bash
# ============================================================================
# ec2/bench-linux.sh — Linux baseline (Ubuntu 24.04 + llm.asm Phase 1 + llama.cpp)
#
#   ec2/bench-linux.sh launch    Ubuntu instance, user-data = ec2/bench/linux-bench.sh,
#                                second volume restored from the unikernel snapshot
#                                (same model.asmbin, bit-identical)
#   ec2/bench-linux.sh wait      poll get-console-output until BENCH_DONE
#   ec2/bench-linux.sh results   print the BENCH| lines
#   ec2/bench-linux.sh save      stop + create an AMI of the root volume only
#                                (builds + GGUF kept: rerun without rebuilding)
#   ec2/bench-linux.sh rerun     stop, make user-data run on every boot, start again
#                                (reuses the builds in /opt/bench: benchmark only)
#   ec2/bench-linux.sh terminate terminate the instance
#
# Reuses build/ec2.env (SNAPSHOT_ID of the unikernel disk); own state in
# build/ec2-linux.env. Needs a public IP for apt / GitHub / Hugging Face; no
# inbound ports, no key pair.
# ============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export AWS_PROFILE="${AWS_PROFILE:-default}"
AWS_REGION="${AWS_REGION:-$(aws configure get region || true)}"
export AWS_REGION AWS_DEFAULT_REGION="$AWS_REGION"
INSTANCE_TYPE="${INSTANCE_TYPE:-m7i-flex.large}"
UBUNTU_PARAM=/aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id
STATE="$ROOT/build/ec2-linux.env"
CONSOLE="$ROOT/build/ec2-linux-console.txt"
TAGS="{Key=Project,Value=ec2-llm-asm},{Key=Name,Value=asm-llm-linux-bench}"

log() { printf '[bench] %s\n' "$*" >&2; }
die() { printf '[bench] error: %s\n' "$*" >&2; exit 1; }
load() { [[ -f "$STATE" ]] && source "$STATE" || true; }
save_state() { touch "$STATE"; grep -v "^$1=" "$STATE" > "$STATE.tmp" || true; echo "$1=$2" >> "$STATE.tmp"; mv "$STATE.tmp" "$STATE"; }

cmd_launch() {
    source "$ROOT/build/ec2.env"
    [[ -n "${SNAPSHOT_ID:-}" ]] || die "no unikernel SNAPSHOT_ID in build/ec2.env"
    local ami subnet iid
    ami=$(aws ssm get-parameters --names "$UBUNTU_PARAM" --query 'Parameters[0].Value' --output text)
    subnet=$(aws ec2 describe-subnets --filters Name=default-for-az,Values=true \
        --query 'Subnets[0].SubnetId' --output text)
    log "launching $INSTANCE_TYPE Ubuntu 24.04 ($ami) + model volume from $SNAPSHOT_ID ..."
    iid=$(aws ec2 run-instances \
        --image-id "$ami" --instance-type "$INSTANCE_TYPE" --count 1 \
        --network-interfaces "DeviceIndex=0,SubnetId=$subnet,AssociatePublicIpAddress=true" \
        --block-device-mappings \
            "DeviceName=/dev/sda1,Ebs={VolumeSize=12,VolumeType=gp3,DeleteOnTermination=true}" \
            "DeviceName=/dev/sdf,Ebs={SnapshotId=$SNAPSHOT_ID,VolumeType=gp3,DeleteOnTermination=true}" \
        --metadata-options HttpTokens=required,HttpEndpoint=enabled \
        --user-data "file://$ROOT/ec2/bench/linux-bench.sh" \
        --tag-specifications "ResourceType=instance,Tags=[$TAGS]" "ResourceType=volume,Tags=[$TAGS]" \
        --query 'Instances[0].InstanceId' --output text)
    save_state LINUX_INSTANCE_ID "$iid"
    save_state UBUNTU_AMI "$ami"
    log "instance: $iid"
}

cmd_wait() {
    load
    local deadline=$(( $(date +%s) + ${TIMEOUT:-1800} ))
    while (( $(date +%s) < deadline )); do
        aws ec2 get-console-output --instance-id "$LINUX_INSTANCE_ID" --latest \
            --query Output --output text 2>/dev/null | tr -d '\r' > "$CONSOLE" || true
        local last; last=$(grep -ao 'BENCH|step.*' "$CONSOLE" | tail -1 || true)
        log "$(date -u +%H:%M:%S) ${last:-<no BENCH output yet>}"
        grep -aq 'BENCH_DONE' "$CONSOLE" && return 0
        sleep 30
    done
    die "timeout waiting for BENCH_DONE"
}

cmd_results() { load; grep -ao 'BENCH[|_].*' "$CONSOLE"; }

cmd_save() {
    load
    log "stopping $LINUX_INSTANCE_ID for a consistent root snapshot ..."
    aws ec2 stop-instances --instance-ids "$LINUX_INSTANCE_ID" >/dev/null
    aws ec2 wait instance-stopped --instance-ids "$LINUX_INSTANCE_ID"
    local name="asm-llm-linux-bench-$(date -u +%Y%m%d-%H%M%S)" ami
    # Root volume only: the model volume (/dev/sdf) is excluded (NoDevice).
    ami=$(aws ec2 create-image --instance-id "$LINUX_INSTANCE_ID" --name "$name" \
        --description "Ubuntu 24.04 + llm.asm Phase 1 + llama.cpp $(grep -o 'b[0-9]*' "$ROOT/ec2/bench/linux-bench.sh" | head -1) + GGUF Q8_0 in /opt/bench" \
        --block-device-mappings "DeviceName=/dev/sdf,NoDevice=" \
        --tag-specifications "ResourceType=image,Tags=[$TAGS]" "ResourceType=snapshot,Tags=[$TAGS]" \
        --query ImageId --output text)
    save_state LINUX_BENCH_AMI "$ami"
    log "waiting for $ami ..."
    aws ec2 wait image-available --image-ids "$ami"
    aws ec2 describe-images --image-ids "$ami" \
        --query 'Images[0].{ami:ImageId,name:Name,snapshots:BlockDeviceMappings[].Ebs.SnapshotId}' --output json
}

cmd_rerun() {
    load
    local ud="$ROOT/build/bench-userdata.mime"
    # MIME multipart: cloud-config forcing scripts-user on every boot + the script
    python3 -I - "$ROOT/ec2/bench/linux-bench.sh" "$ud" <<'PYEOF'
import sys
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
m = MIMEMultipart()
m.attach(MIMEText("#cloud-config\ncloud_final_modules:\n  - [scripts-user, always]\n", "cloud-config"))
m.attach(MIMEText(open(sys.argv[1]).read(), "x-shellscript"))
open(sys.argv[2], "w").write(m.as_string())
PYEOF
    base64 -w0 "$ud" > "$ud.b64"
    log "stopping $LINUX_INSTANCE_ID ..."
    aws ec2 stop-instances --instance-ids "$LINUX_INSTANCE_ID" >/dev/null
    aws ec2 wait instance-stopped --instance-ids "$LINUX_INSTANCE_ID"
    aws ec2 modify-instance-attribute --instance-id "$LINUX_INSTANCE_ID" \
        --attribute userData --value "file://$ud.b64"
    aws ec2 start-instances --instance-ids "$LINUX_INSTANCE_ID" >/dev/null
    log "restarted $LINUX_INSTANCE_ID with run-always user-data"
}

cmd_terminate() {
    load
    aws ec2 terminate-instances --instance-ids "$LINUX_INSTANCE_ID" >/dev/null
    aws ec2 wait instance-terminated --instance-ids "$LINUX_INSTANCE_ID"
    log "terminated $LINUX_INSTANCE_ID"
}

case "${1:-}" in
    launch) cmd_launch ;; wait) cmd_wait ;; results) cmd_results ;;
    save) cmd_save ;; rerun) cmd_rerun ;; terminate) cmd_terminate ;;
    *) sed -n '2,18p' "$0"; exit 1 ;;
esac
