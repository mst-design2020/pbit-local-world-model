cd /home/user/pbit-local-world-model
while true; do
  python3 code/star/pipeline.py >> logs/star/pipeline.log 2>&1; rc=$?
  if [ $rc -eq 3 ]; then sleep 120; continue; fi
  break
done
echo "pipeline exit $rc" >> logs/star/pipeline.log
