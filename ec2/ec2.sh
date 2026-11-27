#!/usr/bin/env bash
# ============================================================================
# ec2/ec2.sh — Run asm-llm OS as a bare EC2 Nitro instance (no Linux)
#
#   ec2/ec2.sh upload      raw disk image -> EBS snapshot (EBS direct APIs via aws CLI)
#   ec2/ec2.sh register    snapshot -> AMI (hvm, x86_64, ENA flag, boot mode)
#   ec2/ec2.sh launch      AMI -> instance (no public IP, no key pair)
#   ec2/ec2.sh console     COM1 output via get-console-output (passive)
#   ec2/ec2.sh serial      interactive EC2 Serial Console (SSH to COM1; ~. to quit)
#   ec2/ec2.sh status      instance state + status checks
#   ec2/ec2.sh terminate   terminate the instance
#   ec2/ec2.sh cleanup     terminate + deregister AMI + delete snapshot
#   ec2/ec2.sh all         upload + register + launch
#
# State (snapshot / AMI / instance IDs) lives in build/ec2.env.
# Every resource is tagged Project=ec2-llm-asm so it is easy to find & delete.
#
# Env: AWS_PROFILE (default: default), AWS_REGION (default: profile region),
#      IMG (default: build/asm-llm-os.img), INSTANCE_TYPE (default: m7i-flex.large),
#      BOOT_MODE (uefi | legacy-bios, default: uefi)
# ============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export AWS_PROFILE="${AWS_PROFILE:-default}"
AWS_REGION="${AWS_REGION:-$(aws configure get region || true)}"
[[ -n "$AWS_REGION" ]] || { echo "error: set AWS_REGION" >&2; exit 1; }
export AWS_REGION AWS_DEFAULT_REGION="$AWS_REGION"

IMG="${IMG:-$ROOT/build/asm-llm-os.img}"
INSTANCE_TYPE="${INSTANCE_TYPE:-m7i-flex.large}"   # Free Tier eligible; c7a.* needs a paid plan
BOOT_MODE="${BOOT_MODE:-uefi}"
STATE="$ROOT/build/ec2.env"
TAG_KEY=Project
TAG_VAL=ec2-llm-asm

log() { printf '[ec2] %s\n' "$*" >&2; }
die() { printf '[ec2] error: %s\n' "$*" >&2; exit 1; }

load_state() { [[ -f "$STATE" ]] && source "$STATE" || true; }
save_state() {  # key value
    mkdir -p "$(dirname "$STATE")"
    touch "$STATE"
    grep -v "^$1=" "$STATE" > "$STATE.tmp" || true
    echo "$1=$2" >> "$STATE.tmp"
    mv "$STATE.tmp" "$STATE"
}
tag() {  # resource-id name
    aws ec2 create-tags --resources "$1" \
        --tags "Key=$TAG_KEY,Value=$TAG_VAL" "Key=Name,Value=$2" >/dev/null
}

cmd_upload() {
    [[ -f "$IMG" ]] || die "image not found: $IMG (make os-disk)"
    log "uploading $IMG to an EBS snapshot in $AWS_REGION (EBS direct APIs) ..."
    local snap
    snap=$(python3 -I "$ROOT/ec2/ebs_upload.py" "$IMG" --jobs 16 \
        --description "asm-llm OS disk $(date -u +%Y-%m-%dT%H:%MZ)" \
        --tag "$TAG_KEY=$TAG_VAL" --tag "Name=asm-llm-os")
    [[ "$snap" == snap-* ]] || die "unexpected upload output: $snap"
    save_state SNAPSHOT_ID "$snap"
    log "waiting for $snap to become available ..."
    aws ec2 wait snapshot-completed --snapshot-ids "$snap"
    log "snapshot: $snap"
}

cmd_register() {
    load_state
    [[ -n "${SNAPSHOT_ID:-}" ]] || die "no SNAPSHOT_ID (run upload first)"
    local name="asm-llm-os-$(date -u +%Y%m%d-%H%M%S)"
    log "registering AMI $name from $SNAPSHOT_ID (boot mode: $BOOT_MODE) ..."
    # --ena-support: Nitro instance types require the attribute even though
    # the kernel has no ENA driver. --boot-mode: the image boots either way.
    local ami
    ami=$(aws ec2 register-image \
        --name "$name" \
        --description "asm-llm OS: bare-metal Qwen3-0.6B, x86-64 assembly unikernel" \
        --architecture x86_64 \
        --virtualization-type hvm \
        --ena-support \
        --boot-mode "$BOOT_MODE" \
        --root-device-name /dev/xvda \
        --block-device-mappings "DeviceName=/dev/xvda,Ebs={SnapshotId=$SNAPSHOT_ID,VolumeType=gp3,DeleteOnTermination=true}" \
        --query ImageId --output text)
    tag "$ami" "$name"
    save_state AMI_ID "$ami"
    log "AMI: $ami"
}

cmd_launch() {
    load_state
    [[ -n "${AMI_ID:-}" ]] || die "no AMI_ID (run register first)"
    local subnet
    subnet=$(aws ec2 describe-subnets \
        --filters Name=default-for-az,Values=true Name=state,Values=available \
        --query 'Subnets[0].SubnetId' --output text)
    [[ "$subnet" == subnet-* ]] || die "no default subnet found"
    log "launching $INSTANCE_TYPE from $AMI_ID in $subnet (no public IP, no key pair) ..."
    local iid
    iid=$(aws ec2 run-instances \
        --image-id "$AMI_ID" \
        --instance-type "$INSTANCE_TYPE" \
        --count 1 \
        --network-interfaces "DeviceIndex=0,SubnetId=$subnet,AssociatePublicIpAddress=false" \
        --instance-initiated-shutdown-behavior terminate \
        --metadata-options HttpTokens=required,HttpEndpoint=disabled \
        --tag-specifications "ResourceType=instance,Tags=[{Key=$TAG_KEY,Value=$TAG_VAL},{Key=Name,Value=asm-llm-os}]" \
                             "ResourceType=volume,Tags=[{Key=$TAG_KEY,Value=$TAG_VAL},{Key=Name,Value=asm-llm-os}]" \
        --query 'Instances[0].InstanceId' --output text)
    save_state INSTANCE_ID "$iid"
    log "instance: $iid  (billing until terminated: ec2/ec2.sh terminate)"
    log "COM1 output usually appears in get-console-output within ~1-2 min: ec2/ec2.sh console"
}

cmd_console() {
    load_state
    [[ -n "${INSTANCE_ID:-}" ]] || die "no INSTANCE_ID"
    aws ec2 get-console-output --instance-id "$INSTANCE_ID" --latest \
        --query Output --output text | tr -d '\r'
}

cmd_serial() {
    load_state
    [[ -n "${INSTANCE_ID:-}" ]] || die "no INSTANCE_ID"
    # Dedicated throwaway key (no passphrase): AWS accepts the pushed public
    # key for 60 s, only for this instance's serial port.
    local key="$ROOT/build/serial_ed25519"
    [[ -f "$key" ]] || ssh-keygen -q -t ed25519 -N "" -C "ec2-llm-asm serial" -f "$key"
    aws ec2-instance-connect send-serial-console-ssh-public-key \
        --instance-id "$INSTANCE_ID" --serial-port 0 \
        --ssh-public-key "file://$key.pub" --query Success --output text >/dev/null
    log "connected to COM1 of $INSTANCE_ID; press Enter for the prompt, '~.' to disconnect"
    exec ssh -i "$key" -o IdentitiesOnly=yes \
        -o UserKnownHostsFile="$ROOT/build/serial_known_hosts" -o StrictHostKeyChecking=accept-new \
        "$INSTANCE_ID.port0@serial-console.ec2-instance-connect.$AWS_REGION.aws"
}

cmd_status() {
    load_state
    [[ -n "${INSTANCE_ID:-}" ]] || die "no INSTANCE_ID"
    aws ec2 describe-instance-status --instance-id "$INSTANCE_ID" --include-all-instances \
        --query 'InstanceStatuses[0].{state:InstanceState.Name,system:SystemStatus.Status,instance:InstanceStatus.Status}' \
        --output table
}

cmd_terminate() {
    load_state
    [[ -n "${INSTANCE_ID:-}" ]] || { log "no instance in state"; return 0; }
    log "terminating $INSTANCE_ID ..."
    aws ec2 terminate-instances --instance-ids "$INSTANCE_ID" >/dev/null
    aws ec2 wait instance-terminated --instance-ids "$INSTANCE_ID"
    save_state INSTANCE_ID ""
    log "terminated"
}

cmd_cleanup() {
    load_state
    cmd_terminate
    if [[ -n "${AMI_ID:-}" ]]; then
        log "deregistering $AMI_ID ..."
        aws ec2 deregister-image --image-id "$AMI_ID"
        save_state AMI_ID ""
    fi
    if [[ -n "${SNAPSHOT_ID:-}" ]]; then
        log "deleting $SNAPSHOT_ID ..."
        aws ec2 delete-snapshot --snapshot-id "$SNAPSHOT_ID"
        save_state SNAPSHOT_ID ""
    fi
    log "remaining resources tagged $TAG_KEY=$TAG_VAL:"
    aws resourcegroupstaggingapi get-resources --tag-filters "Key=$TAG_KEY,Values=$TAG_VAL" \
        --query 'ResourceTagMappingList[].ResourceARN' --output text
}

case "${1:-}" in
    upload)    cmd_upload ;;
    register)  cmd_register ;;
    launch)    cmd_launch ;;
    console)   cmd_console ;;
    serial)    cmd_serial ;;
    status)    cmd_status ;;
    terminate) cmd_terminate ;;
    cleanup)   cmd_cleanup ;;
    all)       cmd_upload; cmd_register; cmd_launch ;;
    *) sed -n '2,20p' "$0"; exit 1 ;;
esac
