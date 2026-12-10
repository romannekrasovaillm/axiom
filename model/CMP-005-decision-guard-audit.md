---
id: CMP-005
type: cmp
title: "Guard, конверт, аудит и поверхности"
status: "active"
code_roots: [[, s, r, c, /, s, l, m, _, c, o, m, p, o, n, e, n, t, s, /, d, e, c, i, s, i, o, n, /, g, u, a, r, d, ., p, y, ,,  , s, r, c, /, s, l, m, _, c, o, m, p, o, n, e, n, t, s, /, d, e, c, i, s, i, o, n, /, a, u, d, i, t, ., p, y, ,,  , s, r, c, /, s, l, m, _, c, o, m, p, o, n, e, n, t, s, /, d, e, c, i, s, i, o, n, /, e, n, v, e, l, o, p, e, ., p, y, ,,  , s, r, c, /, s, l, m, _, c, o, m, p, o, n, e, n, t, s, /, a, p, i, ]]
implements: [AD-2, AD-3, AD-4, AD-6]
---

policy pre-check, монотонный post-guard, fail-safe unavailable, append-only журнал с hash-цепочкой, три поверхности одного конверта.
