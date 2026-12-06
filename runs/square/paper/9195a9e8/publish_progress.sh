set -eu
source "$(dirname "$0")/environment.sh"
export GIT_SSH_COMMAND="ssh -i $HOME/.ssh/rlinf_deploy -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=12"
rel=runs/square/paper/9195a9e8/progress
publish(){
 "$P" "$F/aggregate.py" && "$P" "$F/progress.py" || return 1
 test "$(git branch --show-current)" = object-credit-square || return 1
 git add -- "$rel" || return 1
 if ! git diff --cached --quiet -- "$rel"; then
   git -c user.name='Yang Wang' -c user.email='67575830+Brown-yang@users.noreply.github.com' commit -s --only -m 'chore(embodiment): sync measured Square experiment progress' -- "$rel" || return 1
 fi
 git push ssh://git@ssh.github.com:443/Brown-yang/RLinf.git HEAD:refs/heads/object-credit-square
}
while :; do
 if ! publish; then sleep 300; continue; fi
 if ! tmux list-sessions -F '#{session_name}' | grep -Eq '^sq9195_(eval|raw|ref|wancredit|pairs|controls|boundaries|measure|diagnostic|calibration)'; then break; fi
 sleep 1800
done
