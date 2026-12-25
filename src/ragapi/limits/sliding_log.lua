-- Sliding-window log. Redis runs a script as one step, so two servers can't both take
-- the last free place.
-- KEYS[1] caller, ARGV: limit, window in microseconds, unique id of this request
-- Returns {allowed, remaining, microseconds until the oldest request leaves the window}
local limit = tonumber(ARGV[1])
local window = tonumber(ARGV[2])

-- Redis's clock, so servers with different clocks still agree.
local t = redis.call('TIME')
local now = tonumber(t[1]) * 1000000 + tonumber(t[2])

redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', string.format('%.0f', now - window))
local used = redis.call('ZCARD', KEYS[1])
local allowed = 0
if used < limit then
  redis.call('ZADD', KEYS[1], string.format('%.0f', now), ARGV[3])
  redis.call('PEXPIRE', KEYS[1], math.ceil(window / 1000))
  used = used + 1
  allowed = 1
end

local oldest = redis.call('ZRANGE', KEYS[1], 0, 0, 'WITHSCORES')
local wait = window
if oldest[2] then
  wait = tonumber(oldest[2]) + window - now
end
return {allowed, limit - used, wait}
