[CmdletBinding()]
param(
    [string]$AwsCli = 'C:\Program Files\Amazon\AWSCLIV2\aws.exe',
    [string]$SshKey = "$env:USERPROFILE\.ssh\ec2-i-07177183d728a5a88",
    [ValidatePattern('^[a-zA-Z0-9_-]{2,64}$')]
    [string]$SessionName = 'tts-staging-acceptance',
    [ValidatePattern('^[a-zA-Z0-9_-]{1,70}\.json$')]
    [string]$CredentialFile = 'worker-sts.json',
    [ValidateRange(900, 3600)]
    [int]$DurationSeconds = 3600
)

$ErrorActionPreference = 'Stop'
$awsAccount = '012158585998'
$region = 'ap-southeast-1'
$instance = 'i-07177183d728a5a88'
$dispatcherRole = 'tts-server-dispatcher-s3'
$workerRole = 'tts-colab-staging-put'
$grantName = 'IssueOneStagingWorkerSession'
$ownerArn = "arn:aws:iam::${awsAccount}:root"
$dispatcherArn = "arn:aws:iam::${awsAccount}:role/$dispatcherRole"
$workerArn = "arn:aws:iam::${awsAccount}:role/$workerRole"
$instanceArn = "arn:aws:ec2:${region}:${awsAccount}:instance/$instance"

function Invoke-Aws([string[]]$Arguments) {
    $result = & $AwsCli @Arguments --region $region --no-cli-pager
    if ($LASTEXITCODE -ne 0) {
        throw "AWS $($Arguments[0]) $($Arguments[1]) failed"
    }
    return $result
}

function Write-Policy([string]$Name, $Policy) {
    $path = Join-Path $scratch $Name
    $Policy | ConvertTo-Json -Depth 12 -Compress | Set-Content -LiteralPath $path -Encoding utf8
    return "file://$path"
}

function Get-WorkerTrust {
    Invoke-Aws @('iam', 'get-role', '--role-name', $workerRole,
        '--query', 'Role.AssumeRolePolicyDocument', '--output', 'json') | ConvertFrom-Json
}

function Get-DispatcherPolicies {
    Invoke-Aws @('iam', 'list-role-policies', '--role-name', $dispatcherRole,
        '--query', 'PolicyNames', '--output', 'json') | ConvertFrom-Json
}

$callerAccount = Invoke-Aws @('sts', 'get-caller-identity', '--query', 'Account', '--output', 'text')
if ($callerAccount -ne $awsAccount) { throw 'AWS CLI is authenticated to a different account' }

$target = (Invoke-Aws @('ec2', 'describe-instances', '--instance-ids', $instance, '--query',
    'Reservations[0].Instances[0].{IP:PublicIpAddress,Profile:IamInstanceProfile.Arn,State:State.Name}',
    '--output', 'json') | ConvertFrom-Json)
if ($target.State -ne 'running' -or $target.IP -notmatch '^\d{1,3}(\.\d{1,3}){3}$' -or
    $target.Profile -ne "arn:aws:iam::${awsAccount}:instance-profile/$dispatcherRole") {
    throw 'Expected a running tts-server with the dedicated dispatcher instance profile'
}

$existingTrust = Get-WorkerTrust
$statement = $existingTrust.Statement
if ($statement.Count -ne 1 -or $statement.Effect -ne 'Allow' -or
    $statement.Principal.AWS -ne $ownerArn -or $statement.Action -ne 'sts:AssumeRole' -or
    $statement.Condition.ArnEquals.'aws:PrincipalArn' -ne $ownerArn -or
    @(Get-DispatcherPolicies) -contains $grantName) {
    throw 'Worker trust has changed or a staging grant is already active'
}

$scratch = Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString('N'))
[IO.Directory]::CreateDirectory($scratch) | Out-Null
$openedWindow = $false
try {
    $restoreTrust = Write-Policy 'original-trust.json' $existingTrust
    $temporaryTrust = Write-Policy 'temporary-trust.json' @{
        Version = '2012-10-17'
        Statement = @(@{
            Effect = 'Allow'
            Principal = @{AWS = $ownerArn}
            Action = 'sts:AssumeRole'
            Condition = @{ArnEquals = @{'aws:PrincipalArn' = $dispatcherArn; 'ec2:SourceInstanceARN' = $instanceArn}}
        })
    }
    $grant = Write-Policy 'temporary-grant.json' @{
        Version = '2012-10-17'
        Statement = @(@{
            Effect = 'Allow'
            Action = 'sts:AssumeRole'
            Resource = $workerArn
            Condition = @{ArnEquals = @{'ec2:SourceInstanceARN' = $instanceArn}}
        })
    }
    $openedWindow = $true
    Invoke-Aws @('iam', 'update-assume-role-policy', '--role-name', $workerRole, '--policy-document', $temporaryTrust)
    Invoke-Aws @('iam', 'put-role-policy', '--role-name', $dispatcherRole, '--policy-name', $grantName, '--policy-document', $grant)

    $remote = @'
set -eu
umask 077
directory="$HOME/.config/swamp-tts-staging"
mkdir -p "$directory"
chmod 0700 "$directory"
temporary=$(mktemp "$directory/worker-sts.XXXXXX")
trap 'rm -f "$temporary"' EXIT
destination="$directory/$4"
for attempt in 1 2 3 4 5 6 7 8; do
    if AWS_PAGER= aws sts assume-role --no-cli-pager --region "$1" --role-arn "$2" \
        --role-session-name "$3" --duration-seconds "$5" --cli-connect-timeout 5 --cli-read-timeout 8 > "$temporary"; then
        mv -f "$temporary" "$destination"
        stat --format '%n mode=%a owner=%U' "$destination"
        python3 -c 'import json, sys; print("Expiration UTC", json.load(open(sys.argv[1]))["Credentials"]["Expiration"])' "$destination"
        exit 0
    fi
    sleep 3
done
exit 1
'@
    $remote -replace "`r`n", "`n" | ssh -o BatchMode=yes -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes `
        -o ConnectTimeout=5 -i $SshKey "ubuntu@$($target.IP)" `
        "bash -s -- $region $workerArn $SessionName $CredentialFile $DurationSeconds"
    if ($LASTEXITCODE -ne 0) { throw 'EC2 did not issue a staging worker session' }
} finally {
    try {
        if ($openedWindow) {
            try {
                Invoke-Aws @('iam', 'delete-role-policy', '--role-name', $dispatcherRole, '--policy-name', $grantName)
            } finally {
                Invoke-Aws @('iam', 'update-assume-role-policy', '--role-name', $workerRole, '--policy-document', $restoreTrust)
            }
            if (@(Get-DispatcherPolicies) -contains $grantName -or
                (Get-WorkerTrust).Statement.Condition.ArnEquals.'aws:PrincipalArn' -ne $ownerArn) {
                throw 'Check IAM immediately. The temporary staging grant or trust remains.'
            }
            'Temporary staging role grant removed and original trust restored.'
        }
    } finally {
        Get-ChildItem -LiteralPath $scratch -File | Remove-Item
        Remove-Item -LiteralPath $scratch
    }
}
