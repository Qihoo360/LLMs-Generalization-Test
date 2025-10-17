#!/bin/bash

opts="model_name:,model_path:,task_name:,config_name:,num_fewshot:,batch_size:,limit:,parallelize,reuse:,gen_kwargs:"

OPTS=$(getopt --options $opts --longoptions $opts --name $0 -- "$@")

if [ $? != 0 ] ; then 
echo "Failed parsing options." >&2 ; 
exit 1 ; 
fi

eval set -- "$OPTS"

model_name=""
model_path=""
task_name=""
config_name=""
num_fewshot=0
batch_size="auto:4"
limit=""
parallelize=false
reuse=""
gen_kwargs=""

while true; do
  case "$1" in
    --model_name) model_name="$2" ; shift 2 ;;
    --model_path) model_path="$2" ; shift 2 ;;
    --task_name) task_name="$2" ; shift 2 ;;
    --config_name) config_name="$2" ; shift 2 ;;
    --num_fewshot) num_fewshot=$2 ; shift 2 ;;
    --batch_size) batch_size="$2" ; shift 2 ;;
    --limit) limit="$2" ; shift 2 ;;
    --parallelize) parallelize=true ; shift 1;;
    --reuse) reuse="$2" ; shift 2 ;;
    --gen_kwargs) gen_kwargs="$2" ; shift 2 ;;
    --) shift ; break ;;
    *) echo "Internal error!" ; exit 1 ;;
  esac
done

if [ -z "$model_name" ] || [ -z "$model_path" ] || [ -z "$task_name" ] || [ -z "$config_name" ] || [ -z "$num_fewshot" ]; then
  echo "model_name, model_path, task_name, config_name and num_fewshot arguments are required"
  exit 1
fi

if [ "$HELP" ]; then
  echo "This script accepts --model_name  --model_path --task_name --config_name --num_fewshot --batch_size arguments"
fi

work_dir=/zhaoguangxiang-data/harness/code/pitfalls
cd ${work_dir}

current=`date "+%Y-%m-%d_%H-%M-%S"`
echo ${current}
log_path=${work_dir}/logs/${model_name}/${task_name}/${config_name}_${current}.log
output_path=${work_dir}/results/${model_name}/${task_name}/${current}
mkdir -p ${work_dir}/logs/${model_name}/${task_name}
mkdir -p ${output_path}

echo "model_name: $model_name"
echo "model_path: $model_path"
echo "task_name: $task_name"
echo "config_name: $config_name"
echo "num_fewshot: $num_fewshot"
echo "batch_size: $batch_size"
echo "log_path: $log_path"
echo "output_path: $output_path"
echo "gen_kwargs: $gen_kwargs"
if [ "${reuse}" != "" ]; then
    echo "reuse: $reuse"
fi
if [ "${limit}" != "" ]; then
    echo "limit: $limit"
fi
echo "----------------------"

if [ "${reuse}" == "" ]; then
  cache_path=${work_dir}/cache/${model_name}/${task_name}/${current}/
else
  cache_path=${work_dir}/cache/${model_name}/${task_name}/${reuse}/
fi

model_args="pretrained=${model_path},max_length=4096,parallelize=True"
gen_kwargs="do_sample=False,${gen_kwargs}"

ARGS="--model hf 
    --include_path ${work_dir}/tasks 
    --model_args ${model_args} 
    --tasks ${task_name} 
    --use_cache ${cache_path}
    --num_fewshot ${num_fewshot} 
    --batch_size ${batch_size} 
    --gen_kwargs ${gen_kwargs}
    --output_path ${output_path} 
    --log_samples "
if [ "${limit}" != "" ]; then
    ARGS="${ARGS} --limit ${limit}"
fi

lm_eval ${ARGS} \
    > ${log_path} 2>&1 \
    && echo "${log_path} 运行成功！" | tee -a ${log_path} > /dev/null \
    || echo "${log_path} 运行失败！" | tee -a ${log_path} > /dev/null \
    && tail ${log_path}
