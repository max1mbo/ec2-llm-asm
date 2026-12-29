#!/usr/bin/env bash
# ============================================================================
# ec2/ec2.sh — Run asm-llm OS as a bare EC2 Nitro instance (no Linux)
#
#   ec2/ec2.sh upload      raw disk image -> EBS snapshot (EBS direct APIs via aws CLI)
#   ec2/ec2.sh register    snapshot -> AMI (hvm, x86_64, ENA flag, boot mode)
#   ec2/ec2.sh model-upload   MODEL (.asmbin) -> its own EBS snapshot, the file as
#                          a plain binary from LBA 0; launch attaches it as a
#                          second volume and the kernel reads the model from it
#                          over NVMe (boot image: make os-disk MODEL=none)
#   ec2/ec2.sh model-delete   delete that snapshot (cleanup keeps it)
#   ec2/ec2.sh launch      AMI -> instance (no public IP, no key pair)
#   ec2/ec2.sh net-plan    pick subnet + private IP, security group open to
#                          this machine's public IP /32 only (TCP PORT, ICMP)
#   NET=1 ec2/ec2.sh launch   ... with that private IP, a public IP and the SG
#   NET=1 DHCP=1 ec2/ec2.sh launch   ... an image without ip= (DHCP): any address
#   USERDATA="ctx=8192 threads=2" ec2/ec2.sh launch   ... options for a kernel
#                          booted with userdata=1 (read from IMDSv2 at boot)
#   ec2/ec2.sh start       start the stopped instance, refresh its public IP
#   ec2/ec2.sh update      replace the instance's root volume with AMI_ID (a newly
#                          registered kernel image): same instance, network, user-data
#                          and model volume (already hydrated: no cold EBS reads)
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
#      IMG (default: build/asm-llm-os.img), MODEL (for model-upload),
#      INSTANCE_TYPE (default: m7i-flex.large),
#      BOOT_MODE (uefi | legacy-bios, default: uefi), NET (0|1), DHCP (0|1),
#      USERDATA (kernel options), PORT (7777)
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
NET="${NET:-0}"
DHCP="${DHCP:-0}"
USERDATA="${USERDATA:-}"
PORT="${PORT:-7777}"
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

cmd_model_upload() {
    [[ -f "${MODEL:-}" ]] || die "set MODEL=path/to/model.asmbin"
    [[ "$(head -c 4 "$MODEL")" == ASML ]] || die "$MODEL is not an .asmbin"
    local name
    name="asm-llm-model-$(basename "$MODEL" .asmbin)"
    log "uploading $MODEL as a plain-binary volume snapshot ($name) ..."
    local snap
    snap=$(python3 -I "$ROOT/ec2/ebs_upload.py" "$MODEL" --raw --jobs 16 \
        --description "asm-llm model $(basename "$MODEL") (raw .asmbin from LBA 0)" \
        --tag "$TAG_KEY=$TAG_VAL" --tag "Name=$name")
    [[ "$snap" == snap-* ]] || die "unexpected upload output: $snap"
    save_state MODEL_SNAPSHOT_ID "$snap"
    log "waiting for $snap to become available ..."
    aws ec2 wait snapshot-completed --snapshot-ids "$snap"
    log "model snapshot: $snap"
}

cmd_model_delete() {
    load_state
    [[ -n "${MODEL_SNAPSHOT_ID:-}" ]] || { log "no model snapshot in state"; return 0; }
    log "deleting model snapshot $MODEL_SNAPSHOT_ID ..."
    aws ec2 delete-snapshot --snapshot-id "$MODEL_SNAPSHOT_ID"
    save_state MODEL_SNAPSHOT_ID ""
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

cmd_net_plan() {
    load_state
    local subnet cidr vpc myip ip sg
    read -r subnet cidr vpc < <(aws ec2 describe-subnets \
        --filters Name=default-for-az,Values=true Name=state,Values=available \
        --query 'Subnets[0].[SubnetId,CidrBlock,VpcId]' --output text)
    [[ "$subnet" == subnet-* ]] || die "no default subnet found"
    # first free address from .100 (AWS reserves .0-.3 and the last one)
    for off in $(seq 100 120); do
        ip=$(python3 -I -c 'import ipaddress,sys; n=ipaddress.ip_network(sys.argv[1]); print(n.network_address+int(sys.argv[2]))' "$cidr" "$off")
        used=$(aws ec2 describe-network-interfaces \
            --filters "Name=addresses.private-ip-address,Values=$ip" \
            --query 'length(NetworkInterfaces)' --output text)
        [[ "$used" == 0 ]] && break
    done
    myip=$(curl -fsS https://checkip.amazonaws.com | tr -d '[:space:]')
    [[ "$myip" =~ ^[0-9.]+$ ]] || die "could not determine this machine's public IP"
    sg=$(aws ec2 describe-security-groups \
        --filters Name=group-name,Values=ec2-llm-asm-nc "Name=vpc-id,Values=$vpc" \
        --query 'SecurityGroups[0].GroupId' --output text)
    if [[ "$sg" != sg-* ]]; then
        sg=$(aws ec2 create-security-group --group-name ec2-llm-asm-nc --vpc-id "$vpc" \
            --description "asm-llm OS: TCP $PORT + ICMP from one /32" \
            --tag-specifications "ResourceType=security-group,Tags=[{Key=$TAG_KEY,Value=$TAG_VAL}]" \
            --query GroupId --output text)
    fi
    aws ec2 authorize-security-group-ingress --group-id "$sg" --ip-permissions \
        "IpProtocol=tcp,FromPort=$PORT,ToPort=$PORT,IpRanges=[{CidrIp=$myip/32}]" \
        "IpProtocol=icmp,FromPort=-1,ToPort=-1,IpRanges=[{CidrIp=$myip/32}]" >/dev/null 2>&1 || true
    aws ec2 authorize-security-group-ingress --group-id "$sg" --ip-permissions \
        "IpProtocol=udp,FromPort=$((PORT + 1)),ToPort=$((PORT + 1)),IpRanges=[{CidrIp=$myip/32}]" \
        >/dev/null 2>&1 || true         # LLMP (llmp.asm); separate: a duplicate fails the call
    save_state NET_SUBNET "$subnet"
    save_state NET_IP "$ip"
    save_state NET_SG "$sg"
    log "subnet $subnet ($cidr), private ip $ip, sg $sg open to $myip/32 (tcp/$PORT, udp/$((PORT + 1)), icmp)"
    echo "$ip"
}

cmd_launch() {
    load_state
    [[ -n "${AMI_ID:-}" ]] || die "no AMI_ID (run register first)"
    local subnet nic
    subnet=$(aws ec2 describe-subnets \
        --filters Name=default-for-az,Values=true Name=state,Values=available \
        --query 'Subnets[0].SubnetId' --output text)
    [[ "$subnet" == subnet-* ]] || die "no default subnet found"
    nic="DeviceIndex=0,SubnetId=$subnet,AssociatePublicIpAddress=false"
    if [[ "$NET" == 1 ]]; then
        [[ -n "${NET_IP:-}" && -n "${NET_SG:-}" ]] || die "run net-plan first"
        nic="DeviceIndex=0,SubnetId=$NET_SUBNET,PrivateIpAddress=$NET_IP,AssociatePublicIpAddress=true,Groups=$NET_SG"
        if [[ "$DHCP" == 1 ]]; then
            nic="DeviceIndex=0,SubnetId=$NET_SUBNET,AssociatePublicIpAddress=true,Groups=$NET_SG"
            log "launching $INSTANCE_TYPE from $AMI_ID: DHCP address + public IP, sg $NET_SG ..."
        else
            log "launching $INSTANCE_TYPE from $AMI_ID: ip $NET_IP + public IP, sg $NET_SG ..."
        fi
    else
        log "launching $INSTANCE_TYPE from $AMI_ID in $subnet (no public IP, no key pair) ..."
    fi
    local bdm=()
    if [[ -n "${MODEL_SNAPSHOT_ID:-}" ]]; then
        log "model volume from $MODEL_SNAPSHOT_ID"
        bdm=(--block-device-mappings "DeviceName=/dev/sdf,Ebs={SnapshotId=$MODEL_SNAPSHOT_ID,VolumeType=gp3,DeleteOnTermination=true}")
    fi
    # IMDS stays off unless the kernel reads user-data (IMDSv2 only, 1 hop)
    local meta=(--metadata-options HttpTokens=required,HttpEndpoint=disabled)
    if [[ -n "$USERDATA" ]]; then
        log "user-data: $USERDATA"
        meta=(--metadata-options HttpTokens=required,HttpEndpoint=enabled,HttpPutResponseHopLimit=1
              --user-data "$USERDATA")
    fi
    local iid
    iid=$(aws ec2 run-instances \
        --image-id "$AMI_ID" \
        "${bdm[@]}" \
        --instance-type "$INSTANCE_TYPE" \
        --count 1 \
        --network-interfaces "$nic" \
        --instance-initiated-shutdown-behavior terminate \
        "${meta[@]}" \
        --tag-specifications "ResourceType=instance,Tags=[{Key=$TAG_KEY,Value=$TAG_VAL},{Key=Name,Value=asm-llm-os}]" \
                             "ResourceType=volume,Tags=[{Key=$TAG_KEY,Value=$TAG_VAL},{Key=Name,Value=asm-llm-os}]" \
        --query 'Instances[0].InstanceId' --output text)
    save_state INSTANCE_ID "$iid"
    log "instance: $iid  (billing until terminated: ec2/ec2.sh terminate)"
    if [[ "$NET" == 1 ]]; then
        aws ec2 wait instance-running --instance-ids "$iid"
        local pub
        pub=$(aws ec2 describe-instances --instance-ids "$iid" \
            --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
        save_state PUBLIC_IP "$pub"
        log "public ip: $pub   ->   nc $pub $PORT"
    fi
    log "COM1 output usually appears in get-console-output within ~1-2 min: ec2/ec2.sh console"
}

refresh_public_ip() {
    local pub
    pub=$(aws ec2 describe-instances --instance-ids "$INSTANCE_ID" \
        --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
    [[ "$pub" == None ]] && return 0
    save_state PUBLIC_IP "$pub"
    log "public ip: $pub"
}

cmd_start() {
    load_state
    [[ -n "${INSTANCE_ID:-}" ]] || die "no INSTANCE_ID"
    log "starting $INSTANCE_ID ..."
    aws ec2 start-instances --instance-ids "$INSTANCE_ID" >/dev/null
    aws ec2 wait instance-running --instance-ids "$INSTANCE_ID"
    refresh_public_ip
}

cmd_update() {
    load_state
    [[ -n "${INSTANCE_ID:-}" && -n "${AMI_ID:-}" ]] || die "need INSTANCE_ID and AMI_ID (register first)"
    local state task ts
    state=$(aws ec2 describe-instances --instance-ids "$INSTANCE_ID" \
        --query 'Reservations[0].Instances[0].State.Name' --output text)
    [[ "$state" == running ]] || die "$INSTANCE_ID is $state: a root volume is replaced on a running instance (ec2/ec2.sh start)"
    log "replacing the root volume of $INSTANCE_ID with $AMI_ID (the instance restarts) ..."
    task=$(aws ec2 create-replace-root-volume-task --instance-id "$INSTANCE_ID" --image-id "$AMI_ID" \
        --delete-replaced-root-volume \
        --tag-specifications "ResourceType=replace-root-volume-task,Tags=[{Key=$TAG_KEY,Value=$TAG_VAL}]" \
        --query 'ReplaceRootVolumeTask.ReplaceRootVolumeTaskId' --output text)
    while :; do
        ts=$(aws ec2 describe-replace-root-volume-tasks --replace-root-volume-task-ids "$task" \
            --query 'ReplaceRootVolumeTasks[0].TaskState' --output text)
        case "$ts" in
            succeeded) break ;;
            failed|failed-detached) die "replace root volume task $task: $ts" ;;
        esac
        sleep 2
    done
    log "root volume replaced ($task)"
    refresh_public_ip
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
    if [[ -n "${NET_SG:-}" ]]; then
        log "deleting security group $NET_SG ..."
        aws ec2 delete-security-group --group-id "$NET_SG" && save_state NET_SG ""
    fi
    [[ -n "${MODEL_SNAPSHOT_ID:-}" ]] && log "kept model snapshot $MODEL_SNAPSHOT_ID (ec2/ec2.sh model-delete)"
    log "remaining resources tagged $TAG_KEY=$TAG_VAL:"
    aws resourcegroupstaggingapi get-resources --tag-filters "Key=$TAG_KEY,Values=$TAG_VAL" \
        --query 'ResourceTagMappingList[].ResourceARN' --output text
}

case "${1:-}" in
    upload)    cmd_upload ;;
    register)  cmd_register ;;
    model-upload) cmd_model_upload ;;
    model-delete) cmd_model_delete ;;
    launch)    cmd_launch ;;
    net-plan)  cmd_net_plan ;;
    start)     cmd_start ;;
    update)    cmd_update ;;
    console)   cmd_console ;;
    serial)    cmd_serial ;;
    status)    cmd_status ;;
    terminate) cmd_terminate ;;
    cleanup)   cmd_cleanup ;;
    all)       cmd_upload; cmd_register; cmd_launch ;;
    *) sed -n '2,/^set -euo/p' "$0" | sed '$d'; exit 1 ;;
esac
