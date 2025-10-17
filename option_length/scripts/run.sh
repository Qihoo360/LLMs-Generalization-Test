#!/bin/bash

opts="model_type:,model_name:,model_path:,task_name:,config_name:,num_fewshot:,batch_size:,limit:,model_args:,reuse:,accelerate_config:,gen_kwargs:"

OPTS=$(getopt --options $opts --longoptions $opts --name $0 -- "$@")

if [ $? != 0 ] ; then 
echo "Failed parsing options." >&2 ; 
exit 1 ; 
fi

eval set -- "$OPTS"

model_type="hf"
model_name=""
model_path=""
task_name=""
config_name=""
num_fewshot=0
batch_size="auto:4"
limit=""
model_args=""
reuse=""
accelerate_config=""
gen_kwargs=""

while true; do
  case "$1" in
    --model_type) model_type="$2" ; shift 2 ;;
    --model_name) model_name="$2" ; shift 2 ;;
    --model_path) model_path="$2" ; shift 2 ;;
    --task_name) task_name="$2" ; shift 2 ;;
    --config_name) config_name="$2" ; shift 2 ;;
    --num_fewshot) num_fewshot=$2 ; shift 2 ;;
    --batch_size) batch_size="$2" ; shift 2 ;;
    --limit) limit="$2" ; shift 2 ;;
    --model_args) model_args="$2" ; shift 2 ;;
    --reuse) reuse="$2" ; shift 2 ;;
    --accelerate_config) accelerate_config="$2" ; shift 2 ;;
    --gen_kwargs) gen_kwargs="$2" ; shift 2 ;;
    --) shift ; break ;;
    *) echo "Internal error!" ; exit 1 ;;
  esac
done

if [ -z "$model_name" ] || [ -z "$task_name" ] || [ -z "$config_name" ] || [ -z "$num_fewshot" ]; then
  echo "model_name, task_name, config_name and num_fewshot arguments are required"
  exit 1
fi

if [ "$HELP" ]; then
  echo "This script accepts --model_type --model_name  --model_path --task_name --config_name --num_fewshot --batch_size --limit --model_args arguments"
fi

current=`date "+%Y-%m-%d_%H-%M-%S"`
echo ${current}
log_path=${work_dir}/logs/${model_name}/${task_name}/${config_name}_${current}.log
output_path=${work_dir}/results/${model_name}/${task_name}/${current}
mkdir -p ${work_dir}/logs/${model_name}/${task_name}
mkdir -p ${output_path}

echo "model_type: $model_type"
echo "model_name: $model_name"
echo "model_path: $model_path"
echo "task_name: $task_name"
echo "config_name: $config_name"
echo "num_fewshot: $num_fewshot"
echo "batch_size: $batch_size"
echo "model_args: $model_args"
echo "log_path: $log_path"
echo "output_path: $output_path"
if [ "${gen_kwargs}" != "" ]; then
  echo "gen_kwargs: $gen_kwargs"
fi
if [ "${reuse}" != "" ]; then
  echo "reuse: $reuse"
fi
if [ "${limit}" != "" ]; then
  echo "limit: $limit"
fi
if [ "${accelerate_config}" != "" ]; then
  echo "accelerate_config: $accelerate_config"
fi
echo "----------------------"



if [ "${reuse}" == "" ]; then
  cache_path=${work_dir}/cache/${model_name}/${task_name}/${current}/
else
  cache_path=${work_dir}/cache/${model_name}/${task_name}/${reuse}/
fi

if [ "${model_type}" == "hf" ]; then
  if [ "${model_args}" == "" ]; then
    model_args="pretrained=${model_path},max_length=4096"
  else
    model_args="pretrained=${model_path},max_length=4096,${model_args}"
  fi

  if [ "${gen_kwargs}" == "" ]; then
    gen_kwargs="do_sample=False"
  else
    gen_kwargs="do_sample=False,${gen_kwargs}"
  fi
else
  model_args="model=${model_name},${model_args}"
  if [ "${gen_kwargs}" == "" ]; then
    gen_kwargs="do_sample=False"
  else
    gen_kwargs="do_sample=False,${gen_kwargs}"
  fi
fi

ARGS="--model ${model_type} 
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

if [ "${model_type}" == "hf" ]; then
  if [ "${accelerate_config}" != "" ]; then
    accelerate launch --config_file ${accelerate_config} \
      -m lm_eval ${ARGS} \
      > ${log_path} 2>&1 \
      && echo "${log_path} 运行成功！" | tee -a ${log_path} > /dev/null \
      || echo "${log_path} 运行失败！" | tee -a ${log_path} > /dev/null \
      && tail ${log_path}
  else
    accelerate launch -m lm_eval ${ARGS} \
        > ${log_path} 2>&1 \
        && echo "${log_path} 运行成功！" | tee -a ${log_path} > /dev/null \
        || echo "${log_path} 运行失败！" | tee -a ${log_path} > /dev/null \
        && tail ${log_path}
  fi
else
  echo ${ARGS}
  lm_eval ${ARGS} \
    > ${log_path} 2>&1 \
    && echo "${log_path} 运行成功！" | tee -a ${log_path} > /dev/null \
    || echo "${log_path} 运行失败！" | tee -a ${log_path} > /dev/null \
    && tail ${log_path}
fi
