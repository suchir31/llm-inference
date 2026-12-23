# GPU pilot runbook (written 2026-12-23; not run)

Nothing here has been run. Every command that creates or deletes an AWS resource costs money
or changes the account, and is run by the user. Never push; the code travels as a local bundle.
The pilot pass rule is the one fixed on 2026-12-22 in `bench/scale_cuda.py` and is not changed here.

**Machine:** EC2 `g6.12xlarge` in `us-east-1` (4x NVIDIA L4 24 GB, 48 vCPUs, 192 GiB RAM), on-demand.
The pilot uses 2 of the 4 GPUs; the full run, only after the user's OK, uses all 4 on the same host
so the routing calibration carries over.

## 0. Before starting (user)

1. Install AWS CLI v2 and sign in yourself (for example `aws configure sso`).
   Check: `aws sts get-caller-identity`. Never paste keys into a chat or a file in this repo.
2. Quota: Service Quotas console -> Amazon EC2 -> **Running On-Demand G and VT instances**
   (quota code `L-DB2E81BA`), region us-east-1. It counts vCPUs; `g6.12xlarge` needs **48**.
   CLI check: `aws service-quotas get-service-quota --region us-east-1 --service-code ec2 --quota-code L-DB2E81BA --query Quota.Value`
3. Price: <https://aws.amazon.com/ec2/pricing/on-demand/> (Linux, us-east-1, g6.12xlarge).
   Third-party trackers showed about $4.60/hour in December 2026.
4. On the Mac, build the bundle from a clean tree and note the SHA-256 it prints:
   `scripts/make_gpu_bundle.sh`

All commands below run in **bash** on the Mac unless marked "on the host". Set once:

```bash
export AWS_REGION=us-east-1 AWS_DEFAULT_REGION=us-east-1
cd ~/Documents/projects/llm-inference
BUNDLE=$(ls -t dist/llm-inference-gpu-*.tar.gz | head -1); shasum -a 256 "$BUNDLE"
```

## 1. Billing alert (user)

AWS Budgets e-mails when actual spend passes 50% and 80% of $40, and when forecast spend passes
100%. Budget data lags by several hours, so the shutdown timer (step 3) is the real guard.

```bash
ACCT=$(aws sts get-caller-identity --query Account --output text)
EMAIL='you@example.com'   # replace with your address
aws budgets create-budget --account-id "$ACCT" \
  --budget '{"BudgetName":"llm-gpu-pilot","BudgetLimit":{"Amount":"40","Unit":"USD"},"TimeUnit":"MONTHLY","BudgetType":"COST"}' \
  --notifications-with-subscribers "[
    {\"Notification\":{\"NotificationType\":\"ACTUAL\",\"ComparisonOperator\":\"GREATER_THAN\",\"Threshold\":50,\"ThresholdType\":\"PERCENTAGE\"},\"Subscribers\":[{\"SubscriptionType\":\"EMAIL\",\"Address\":\"$EMAIL\"}]},
    {\"Notification\":{\"NotificationType\":\"ACTUAL\",\"ComparisonOperator\":\"GREATER_THAN\",\"Threshold\":80,\"ThresholdType\":\"PERCENTAGE\"},\"Subscribers\":[{\"SubscriptionType\":\"EMAIL\",\"Address\":\"$EMAIL\"}]},
    {\"Notification\":{\"NotificationType\":\"FORECASTED\",\"ComparisonOperator\":\"GREATER_THAN\",\"Threshold\":100,\"ThresholdType\":\"PERCENTAGE\"},\"Subscribers\":[{\"SubscriptionType\":\"EMAIL\",\"Address\":\"$EMAIL\"}]}]"
```

## 2. SSH access from your IP only, and a key pair

```bash
MYIP=$(curl -s https://checkip.amazonaws.com)
VPC=$(aws ec2 describe-vpcs --filters Name=isDefault,Values=true --query 'Vpcs[0].VpcId' --output text)
SG=$(aws ec2 create-security-group --group-name llm-gpu-pilot-ssh --description "SSH from one IP" \
       --vpc-id "$VPC" --query GroupId --output text)
aws ec2 authorize-security-group-ingress --group-id "$SG" --protocol tcp --port 22 --cidr "$MYIP/32"
aws ec2 create-key-pair --key-name llm-gpu-pilot --key-type ed25519 \
  --query KeyMaterial --output text > ~/.ssh/llm-gpu-pilot.pem && chmod 600 ~/.ssh/llm-gpu-pilot.pem
KEY=~/.ssh/llm-gpu-pilot.pem
```

If your IP changes later, add the new one with the same `authorize-security-group-ingress` command.

## 3. Launch, with the shutdown timer set at boot

The user-data script runs as root on first boot and schedules a shutdown 150 minutes later.
`--instance-initiated-shutdown-behavior stop` makes that shutdown a **stop**, so the EBS disk and
the results on it survive; a stopped instance bills only its disk (100 GB gp3, about $0.27/day).
The disk is deleted when the instance is terminated (`DeleteOnTermination=true`).

```bash
cat > /tmp/llm-gpu-autostop.sh <<'EOF'
#!/bin/bash
shutdown -h +150 "llm-gpu-pilot auto-stop"
EOF
AMI=$(aws ssm get-parameter \
  --name /aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id \
  --query Parameter.Value --output text)
# AMI: AWS Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04). Verify the parameter
# name in the AWS DLAMI release notes; if it has changed, pick that AMI in the console instead.
ROOTDEV=$(aws ec2 describe-images --image-ids "$AMI" --query 'Images[0].RootDeviceName' --output text)
ID=$(aws ec2 run-instances --image-id "$AMI" --instance-type g6.12xlarge \
  --key-name llm-gpu-pilot --security-group-ids "$SG" \
  --block-device-mappings "DeviceName=$ROOTDEV,Ebs={VolumeSize=100,VolumeType=gp3,DeleteOnTermination=true}" \
  --instance-initiated-shutdown-behavior stop \
  --user-data file:///tmp/llm-gpu-autostop.sh \
  --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=llm-gpu-pilot}]' \
                       'ResourceType=volume,Tags=[{Key=Name,Value=llm-gpu-pilot}]' \
  --query 'Instances[0].InstanceId' --output text)
echo "$ID" > /tmp/llm-gpu-instance-id
aws ec2 wait instance-status-ok --instance-ids "$ID"
HOST=$(aws ec2 describe-instances --instance-ids "$ID" \
  --query 'Reservations[0].Instances[0].PublicIpAddress' --output text); echo "$ID $HOST"
```

Check the timer as soon as you log in (step 4): `ssh -i $KEY ubuntu@$HOST 'cat /run/systemd/shutdown/scheduled'`.
If it is missing, set it by hand: `sudo shutdown -h +150`.

## 4. Copy the bundle, set up, run the 2-GPU pilot

```bash
scp -i "$KEY" "$BUNDLE" ubuntu@$HOST:
ssh -i "$KEY" ubuntu@$HOST
```

On the host:

```bash
sha256sum llm-inference-gpu-*.tar.gz     # must equal the SHA-256 printed on the Mac
cat /run/systemd/shutdown/scheduled       # the auto-stop timer must be listed
tmux new -s run                           # survives an SSH drop; reattach: tmux attach -t run
tar xzf llm-inference-gpu-*.tar.gz && cd llm-inference
scripts/setup_cuda_host.sh pilot 2>&1 | tee ~/pilot-console.log
```

Results are written on the EBS disk under `~/llm-inference/artifacts/scale-cuda-pilot/`
(`pilot_verdict.json` holds the verdict). The pilot stops itself after 60 minutes from preflight.

Pilot PASS (fixed 2026-12-22, `bench/scale_cuda.py` `pilot_verdict`): 0 adapter-vs-direct
integration failures in validate, all 4 runs ok with 0 failed requests, ours 2-worker tok/s
>= 1.7x 1-worker, client and gateway each < 70% of one core, done within 60 minutes.

## 5. Copy the results to the Mac

```bash
mkdir -p artifacts
ssh -i "$KEY" ubuntu@$HOST 'tar czf - -C ~/llm-inference artifacts/scale-cuda-pilot -C ~ pilot-console.log' | tar xzf - -C .
```

(A plain `scp -r ...scale-cuda*` fails in zsh because zsh expands the `*` on the Mac.)

## 6. Decide

- **Pilot FAIL:** stop here. Copy results (step 5), then clean up (step 8). Do not run the full matrix.
- **Pilot PASS:** do not continue without the user's OK. To avoid paying for the GPUs while
  deciding, stop the instance (disk and results kept):
  `aws ec2 stop-instances --instance-ids "$ID"`

## 7. Full run (only with the user's OK)

```bash
aws ec2 start-instances --instance-ids "$ID" && aws ec2 wait instance-status-ok --instance-ids "$ID"
HOST=$(aws ec2 describe-instances --instance-ids "$ID" --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
ssh -i "$KEY" ubuntu@$HOST
```

On the host (user-data does not run again after a restart, so set the timer by hand):

```bash
sudo shutdown -h +240 "llm-gpu full-run auto-stop"
tmux new -s run
cd llm-inference && source .tools/env.sh && python3 bench/scale_cuda.py all 2>&1 | tee ~/full-console.log
```

The full run adopts the pilot's calibration (same GPU model required) and stops itself before
16 GPU-hours, counting the pilot. A restart can fail with `InsufficientInstanceCapacity`; if so,
retry later (results stay on the disk). Copy results back:

```bash
ssh -i "$KEY" ubuntu@$HOST 'tar czf - -C ~/llm-inference artifacts/scale-cuda artifacts/scale-cuda-pilot -C ~ full-console.log' | tar xzf - -C .
```

## 8. Clean up and confirm nothing is billing

```bash
ID=$(cat /tmp/llm-gpu-instance-id)
aws ec2 terminate-instances --instance-ids "$ID"
aws ec2 wait instance-terminated --instance-ids "$ID"
# leftover disks (should be none; delete any listed)
aws ec2 describe-volumes --filters Name=tag:Name,Values=llm-gpu-pilot --query 'Volumes[].[VolumeId,State]' --output text
#   aws ec2 delete-volume --volume-id vol-...
aws ec2 delete-security-group --group-id "$SG"
aws ec2 delete-key-pair --key-name llm-gpu-pilot && rm -f ~/.ssh/llm-gpu-pilot.pem
# confirm: all four should print nothing
aws ec2 describe-instances --filters Name=instance-state-name,Values=pending,running,stopping,stopped --query 'Reservations[].Instances[].InstanceId' --output text
aws ec2 describe-volumes --query 'Volumes[].VolumeId' --output text
aws ec2 describe-addresses --query 'Addresses[].PublicIp' --output text
aws ec2 describe-snapshots --owner-ids self --query 'Snapshots[].SnapshotId' --output text
```

The four confirmation commands cover the whole region, so they also list resources you
created for other purposes; delete only those tagged `llm-gpu-pilot`. Check the
Billing console the next day; keep or delete the budget
(`aws budgets delete-budget --account-id "$ACCT" --budget-name llm-gpu-pilot`).

## Estimated billed time and cost (on-demand, about $4.60/hour; check the current price)

AWS bills the whole instance per second while it runs; GPU-hours = 4 x wall-clock hours.

| Phase | Wall-clock h | Notes |
|---|---|---|
| Launch, boot, copy bundle | 0.10 | assumed |
| Host setup (packages, CMake, Go) | 0.20 | assumed |
| Pilot (preflight, model download, build, validate, calibrate, 4 runs) | <= 1.00 | hard limit in the script |
| Copy back, stop or terminate | 0.10 | assumed |
| **Pilot alone** | **about 1.4 (max 2.5 with the 150-min timer)** | **about $6.40 (max about $11.50)** |
| Restart and re-setup after the pilot | 0.15 | script estimate |
| Full matrix: scaling and routing, cases A and B | 2.13 | script estimate (84 runs) |
| Copy back and terminate | 0.10 | assumed |
| **Everything** | **about 3.8** | **about $17.50**, about 15 GPU-hours |

Extra small charges: EBS 100 GB gp3 (about $0.011/hour, also while stopped), a public IPv4
address (about $0.005/hour while running). The full run's 16 GPU-hour guard equals 4.0 hours of
wall-clock on this machine and does not count boot and setup before the pilot.
