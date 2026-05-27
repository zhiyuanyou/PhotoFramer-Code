export PYTHONPATH=./:$PYTHONPATH

python eval/composition/gen_images_gedit.py \
    --config_file $1 \
    --shard_id $2 \
    --total_shards $3 \
    --device $4
