#!/bin/bash
# relocate.sh NEW_PREFIX : the scripts carry the absolute prefix /data/users/jinpyo (clone at <prefix>/b2d, environments at
# <prefix>/conda_envs and <prefix>/venvs). This rewrites that prefix in the tracked scripts of the clone, in place.
# Example: clone to /data/users/alice/b2d, then  bash setup/relocate.sh /data/users/alice
# docs/, setup/freeze/ and setup/queue220_ref/ are left as they are (they describe our machine). Commit the result on your own branch.
set -eu
NEW=${1:?new prefix, e.g. /data/users/alice}; OLD=/data/users/jinpyo
case $NEW in /*) ;; *) echo "prefix must be absolute"; exit 1;; esac
B=$(cd "$(dirname "$0")/.." && pwd); cd $B
[ "$B" = "$NEW/b2d" ] || echo "note: the clone is at $B, the scripts will point at $NEW/b2d"
n=0
for f in $(git ls-files | grep -v -E '^(docs/|setup/freeze/|setup/queue220_ref/|setup/relocate.sh|README.md)'); do
  grep -q "$OLD" "$f" || continue
  sed -i "s#$OLD#$NEW#g" "$f"; n=$((n + 1))
done
echo "rewrote $n files; left: $(git grep -l "$OLD" | tr '\n' ' ')"
