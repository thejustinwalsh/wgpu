+++
category = "bug-fixes"
area = "metal"
+++

Fix `resolve_query_set` reading timestamps before the preceding pass has written them, which gave zero or stale values.
