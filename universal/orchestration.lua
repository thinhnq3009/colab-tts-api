-- One Redis primary, shared with the dispatcher and the voice registry.
local p = KEYS[1]
local op, id = ARGV[1], ARGV[2]
local clock = redis.call('TIME')
local now = tonumber(clock[1])*1000 + math.floor(tonumber(clock[2])/1000)
local workers = p .. 'workers'
local function runtime(owner) return p .. 'runtime:' .. owner end
local function heartbeat(owner) return p .. 'heartbeat:' .. owner end
local due = p .. 'due'
local active = p .. 'active'
local retention = 7*86400
local group = 'workers'
local function hget(key, field)
    local value = redis.call('HGET', key, field)
    return value and cjson.decode(value) or nil
end
local function jobkey(job) return p .. 'job:' .. job.id end
local function ready(kind) return p .. 'ready:' .. kind end
local function stream(kind) return p .. 'stream:' .. kind end
local function member(job, stage) return job.id .. ':' .. stage.kind end
local function tenantkey(job) return p .. 'active:' .. job.tenant end
local function save(job, stage)
    redis.call('HSET', jobkey(job), stage.kind, cjson.encode(stage))
end
local function remove(job, stage)
    local item = member(job, stage)
    redis.call('ZREM', ready(stage.kind), item)
    redis.call('ZREM', due, item)
    if stage.entry then
        redis.call('XACK', stream(stage.kind), group, stage.entry)
        redis.call('XDEL', stream(stage.kind), stage.entry)
        stage.entry = nil
    end
    stage.token, stage.owner, stage.lease_until = nil, nil, nil
end
local function enqueue(job, stage)
    stage.state, stage.retry_at = 'READY', nil
    stage.entry = redis.call('XADD', stream(stage.kind), '*', 'stage', member(job, stage))
    redis.call('ZADD', ready(stage.kind), stage.queued_at, member(job, stage))
    redis.call('ZADD', due, job.deadline, member(job, stage))
    save(job, stage)
end
local function savejob(job)
    redis.call('HSET', jobkey(job), 'meta', cjson.encode(job))
end
local function settled(job, state, code)
    job.state, job.error = state, code
    job.finished_at = now
    savejob(job)
    redis.call('SREM', active, job.id)
    redis.call('SREM', tenantkey(job), job.id)
    redis.call('EXPIRE', jobkey(job), retention)
    redis.call('EXPIRE', job.idem, retention)
end
local function halt(job, state, code, failed)
    for _, kind in ipairs(job.order) do
        local s = hget(jobkey(job), kind)
        if s.state ~= 'SUCCEEDED' then
            remove(job, s)
            s.state = (kind == failed) and 'FAILED' or 'CANCELLED'
            s.error = code
            save(job, s)
        end
    end
    settled(job, state, code)
end
local function advance(job)
    local complete = true
    for _, kind in ipairs(job.order) do
        local stage = hget(jobkey(job), kind)
        if stage.state ~= 'SUCCEEDED' then complete = false end
        if stage.state == 'BLOCKED' then
            local satisfied = true
            for _, dep in ipairs(stage.deps) do
                if hget(jobkey(job), dep).state ~= 'SUCCEEDED' then satisfied = false end
            end
            if satisfied then
                stage.queued_at = now
                enqueue(job, stage)
            end
        end
    end
    if complete then settled(job, 'SUCCEEDED') end
end
local function retry(job, stage, code, allowed)
    if not allowed or now >= job.deadline or stage.consecutive >= job.max_attempts then
        halt(job, 'FAILED', code, stage.kind)
        return
    end
    remove(job, stage)
    stage.state, stage.error = 'RETRY_WAIT', code
    stage.retries = (stage.retries or 0) + 1
    stage.retry_at = math.min(job.deadline, now + math.min(30000, job.backoff * 2^(stage.consecutive-1)))
    save(job, stage)
    redis.call('ZADD', due, stage.retry_at, member(job, stage))
end
local function running(job)
    return job and (job.state == 'QUEUED' or job.state == 'RUNNING')
end
local function voice_valid(job)
    local v = job.spec.voice
    if type(v) ~= 'table' or not v.registry_key then return true end
    local f = redis.call('HMGET', v.registry_key, 'status', 'revision', 'profile_sha256', 'compatibility')
    return f[1] == 'ready' and f[2] == tostring(v.revision) and f[3] == v.sha256 and f[4] == v.compatibility
end
local function admit(job)
    if redis.call('SCARD', active) >= 32 or redis.call('SCARD', tenantkey(job)) >= 8 then return false end
    redis.call('SADD', active, job.id)
    redis.call('SADD', tenantkey(job), job.id)
    return true
end
if op == 'runtime' then
    redis.call('SET', runtime(id), id, 'PX', ARGV[3])
    return 1
end
if op == 'release' then
    redis.call('ZREM', workers, id)
    return redis.call('DEL', runtime(id), heartbeat(id))
end
if op == 'advertise' then
    if not redis.call('GET', runtime(id)) then return 0 end
    local stale = redis.call('ZRANGEBYSCORE', workers, '-inf', now, 'LIMIT', 0, 128)
    if #stale > 0 then redis.call('ZREM', workers, unpack(stale)) end
    redis.call('SET', heartbeat(id), ARGV[4], 'PX', ARGV[3])
    redis.call('ZADD', workers, now + tonumber(ARGV[3]), id)
    return 1
end
if op == 'workers' then
    local result = {}
    for _, owner in ipairs(redis.call('ZRANGEBYSCORE', workers, '(' .. now, '+inf')) do
        local data = redis.call('GET', heartbeat(owner))
        if data and redis.call('GET', runtime(owner)) then
            table.insert(result, {owner, data})
        end
    end
    -- A worker from the previous release can still be draining during rollout.
    local legacy_owner = redis.call('GET', p .. 'runtime')
    local legacy_data = redis.call('GET', p .. 'heartbeat')
    if legacy_data then table.insert(result, {legacy_owner or '', legacy_data}) end
    return result
end
if op == 'replay' then
    local existing = redis.call('GET', id)
    if not existing then return false end
    local previous = hget(p .. 'job:' .. existing, 'meta')
    if previous and previous.digest == ARGV[3] then return {'existing', existing} end
    return {'conflict'}
end
if op == 'upload_budget' then
    local key = p .. 'upload:' .. id .. ':' .. math.floor(now/60000)
    local used = tonumber(redis.call('GET', key) or '0')
    if used >= 16 then return false end
    redis.call('SET', key, used+1, 'PX', 60000)
    return true
end
if op == 'submit' then
    local job = cjson.decode(ARGV[3])
    local existing = redis.call('GET', job.idem)
    if existing then
        local previous = hget(p .. 'job:' .. existing, 'meta')
        if previous and previous.digest == job.digest then return {'existing', existing} end
        return {'conflict'}
    end
    if not voice_valid(job) then return {'voice_changed'} end
    for _, kind in ipairs(job.order) do
        local reply = redis.pcall('XGROUP', 'CREATE', stream(kind), group, '0', 'MKSTREAM')
        if reply.err and not string.find(reply.err, 'BUSYGROUP', 1, true) then return reply end
    end
    if not admit(job) then return {'capacity'} end
    job.created_at, job.deadline, job.state = now, now + job.ttl, 'QUEUED'
    redis.call('SET', job.idem, job.id)
    savejob(job)
    local graph = cjson.decode(ARGV[4])
    for _, kind in ipairs(job.order) do
        save(job, {kind=kind, state='BLOCKED', deps=graph[kind], attempts=0})
    end
    advance(job)
    return {'created', job.id}
end
if op == 'reconcile' then
    for _, item in ipairs(redis.call('ZRANGEBYSCORE', due, '-inf', now, 'LIMIT', 0, 64)) do
        local jid, kind = string.match(item, '^([^:]+):(.+)$')
        local job = hget(p .. 'job:' .. jid, 'meta')
        if not running(job) then
            redis.call('ZREM', due, item)
        else
            local stage = hget(jobkey(job), kind)
            if now >= job.deadline then halt(job, 'FAILED', 'deadline', kind)
            elseif stage.state == 'RUNNING' then retry(job, stage, 'lease_expired', true)
            elseif stage.state == 'RETRY_WAIT' then enqueue(job, stage) end
        end
    end
    return 1
end
local job = hget(p .. 'job:' .. id, 'meta')
if not job then return false end
if op == 'cancel' or op == 'retry' or op == 'status' or op == 'download_guard' then
    if job.tenant ~= ARGV[3] then return false end
    if op == 'download_guard' then return job.state == 'SUCCEEDED' and voice_valid(job) end
    if op == 'status' then
        local result = {}
        for _, kind in ipairs(job.order) do result[kind] = hget(jobkey(job), kind) end
        return {cjson.encode(job), cjson.encode(result), voice_valid(job) and 1 or 0}
    end
    if op == 'cancel' then
        if not running(job) then return 0 end
        halt(job, 'CANCELLED', 'cancelled')
        return 1
    end
    if job.state ~= 'FAILED' or not voice_valid(job) or not admit(job) then return 0 end
    redis.call('PERSIST', jobkey(job))
    redis.call('PERSIST', job.idem)
    job.state, job.deadline, job.finished_at, job.error = 'QUEUED', now + job.ttl, nil, nil
    savejob(job)
    for _, kind in ipairs(job.order) do
        local stage = hget(jobkey(job), kind)
        if stage.state ~= 'SUCCEEDED' then
            stage.state, stage.consecutive, stage.error = 'BLOCKED', 0, nil
            save(job, stage)
        end
    end
    advance(job)
    return 1
end
if not running(job) or now >= job.deadline then return false end
local stage = hget(jobkey(job), ARGV[3])
if not stage then return false end
if op == 'claim' then
    local owner = ARGV[5]
    if stage.state ~= 'READY' or not redis.call('GET', runtime(owner)) then return false end
    local entries = redis.call('XCLAIM', stream(stage.kind), group, 'runtime', 0, stage.entry, 'FORCE', 'JUSTID')
    if #entries ~= 1 then
        stage.entry = redis.call('XADD', stream(stage.kind), '*', 'stage', member(job, stage))
        redis.call('XCLAIM', stream(stage.kind), group, 'runtime', 0, stage.entry, 'FORCE', 'JUSTID')
    end
    stage.state, stage.token, stage.owner = 'RUNNING', ARGV[4], owner
    stage.attempts, stage.started_at = stage.attempts + 1, now
    stage.first_started_at = stage.first_started_at or now
    stage.consecutive = (stage.consecutive or 0) + 1
    stage.lease_until = math.min(job.deadline, now + tonumber(ARGV[6]))
    redis.call('ZREM', ready(stage.kind), member(job, stage))
    redis.call('ZADD', due, stage.lease_until, member(job, stage))
    save(job, stage)
    job.state = 'RUNNING'
    savejob(job)
    local inputs = {}
    for _, dep in ipairs(stage.deps) do inputs[dep] = hget(jobkey(job), dep).output end
    return {cjson.encode(job), cjson.encode(stage), cjson.encode(inputs)}
end
if stage.state ~= 'RUNNING' or stage.token ~= ARGV[4] or stage.lease_until <= now
    or not redis.call('GET', runtime(stage.owner)) then return false end
if op == 'renew' then
    stage.lease_until = math.min(job.deadline, now + tonumber(ARGV[5]))
    redis.call('ZADD', due, stage.lease_until, member(job, stage))
    save(job, stage)
elseif op == 'fail' then
    retry(job, stage, ARGV[5], ARGV[6] == '1')
elseif op == 'yield' then
    remove(job, stage)
    stage.consecutive, stage.queued_at, stage.error = 0, now, nil
    enqueue(job, stage)
elseif op == 'checkpoint' or op == 'commit' then
    if (stage.kind == 'tts' or stage.kind == 'render') and not voice_valid(job) then
        halt(job, 'FAILED', 'voice_changed', stage.kind)
        return false
    end
    if op == 'checkpoint' then
        stage.checkpoints = stage.checkpoints or {}
        stage.checkpoints[ARGV[5]] = cjson.decode(ARGV[6])
    else
        remove(job, stage)
        stage.state, stage.output, stage.finished_at, stage.error = 'SUCCEEDED', cjson.decode(ARGV[5]), now, nil
    end
    save(job, stage)
    if op == 'commit' then advance(job) end
else
    return redis.error_reply('unknown universal operation')
end
return 1
