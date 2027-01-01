# pipeline を続きから回す。再現待ち（3）は2分ごとに、失敗（1）は3回まで流し直す。OSF 待ち（4）・完了（0）で止まる。
cd /home/user/pbit-local-world-model; fails=0
while true; do
  python3 code/star/pipeline.py >> logs/star/pipeline.log 2>&1; rc=$?
  if [ $rc -eq 3 ]; then sleep 120; continue; fi
  if [ $rc -eq 1 ] && [ $fails -lt 3 ]; then fails=$((fails+1)); sleep 30; continue; fi
  break
done
echo "pipeline exit $rc" >> logs/star/pipeline.log
