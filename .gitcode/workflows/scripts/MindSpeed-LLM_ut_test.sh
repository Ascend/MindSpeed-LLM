#!/bin/bash
# 用于 ModelLink 门禁UT 脚本
# shellcheck source=/dev/null
set -e
WORKSPACE=$1
pr_id=$2
branch=$3
# 进入工作目录
cd "${WORKSPACE}/CODE"
echo "Mindspeed-LLM Workspace is ${WORKSPACE}"
git diff-tree -r --name-only --no-commit-id origin/${branch} HEAD > ${WORKSPACE}/modify.txt
cat ${WORKSPACE}/modify.txt
cd "${WORKSPACE}"

git clone https://gitcode.com/GitHub_Trending/me/Megatron-LM.git
cd Megatron-LM
git checkout core_v0.12.1
cp -r megatron "${WORKSPACE}"/CODE/
cd ..

if [ ${branch} == "master" ]; then
    TORCHAO_ASCEND_VERSION="${TORCHAO_ASCEND_VERSION:-0.18.0.dev20261129160855}"
    # --no-deps keeps the pinned torch/torch_npu intact: the nightly wheel
    # declares torch>=2.11.0, which this repo's base environment may not use.
    TORCHAO_ASCEND_URL="https://ascend.devcloud.huaweicloud.com/pypi/nightly/torchao-ascend/torchao_ascend-${TORCHAO_ASCEND_VERSION}-py3-none-any.whl"
    if pip install --no-deps "${TORCHAO_ASCEND_URL}"; then
        echo "[CI] torchao-ascend pinned: torchao_ascend-${TORCHAO_ASCEND_VERSION}"
    else
        echo "[CI][ERROR] failed to install torchao_ascend-${TORCHAO_ASCEND_VERSION} from ${TORCHAO_ASCEND_URL}"
        echo "[CI][HINT] the nightly index may have rotated this build; check"
        echo "[CI][HINT] https://ascend.devcloud.huaweicloud.com/pypi/nightly/torchao-ascend/"
        echo "[CI][HINT] and re-run with TORCHAO_ASCEND_VERSION set to an available build"
        exit 1
    fi

    git clone https://gitcode.com/Ascend/FSDPTurbo.git
    cd FSDPTurbo
    git checkout c2d9131a
    cp -r fsdp_turbo "${WORKSPACE}"/CODE/
    cd ..

    git clone https://gitcode.com/ascend/MindSpeed.git
    cd MindSpeed
    git checkout master
    cp -r mindspeed "${WORKSPACE}"/CODE/

elif [ ${branch} == "26.3.0" ]; then
    TORCHAO_ASCEND_VERSION="${TORCHAO_ASCEND_VERSION:-0.18.0.dev20261129160855}"
    # --no-deps keeps the pinned torch/torch_npu intact: the nightly wheel
    # declares torch>=2.11.0, which this repo's base environment may not use.
    TORCHAO_ASCEND_URL="https://ascend.devcloud.huaweicloud.com/pypi/nightly/torchao-ascend/torchao_ascend-${TORCHAO_ASCEND_VERSION}-py3-none-any.whl"
    if pip install --no-deps "${TORCHAO_ASCEND_URL}"; then
        echo "[CI] torchao-ascend pinned: torchao_ascend-${TORCHAO_ASCEND_VERSION}"
    else
        echo "[CI][ERROR] failed to install torchao_ascend-${TORCHAO_ASCEND_VERSION} from ${TORCHAO_ASCEND_URL}"
        echo "[CI][HINT] the nightly index may have rotated this build; check"
        echo "[CI][HINT] https://ascend.devcloud.huaweicloud.com/pypi/nightly/torchao-ascend/"
        echo "[CI][HINT] and re-run with TORCHAO_ASCEND_VERSION set to an available build"
        exit 1
    fi

    git clone https://gitcode.com/Ascend/FSDPTurbo.git
    cd FSDPTurbo
    git checkout 26.3.0
    cp -r fsdp_turbo "${WORKSPACE}"/CODE/
    cd ..

    git clone https://gitcode.com/ascend/MindSpeed.git
    cd MindSpeed
    git checkout 26.3.0_core_r0.12.1
    cp -r mindspeed "${WORKSPACE}"/CODE/

elif [ ${branch} == "26.2.0" ]; then
    git clone https://gitcode.com/Ascend/FSDPTurbo.git
    cd FSDPTurbo
    git checkout 26.2.0
    cp -r fsdp_turbo "${WORKSPACE}"/CODE/
    cd ..

    git clone https://gitcode.com/ascend/MindSpeed.git
    cd MindSpeed
    git checkout 26.2.0_core_r0.12.1
    cp -r mindspeed "${WORKSPACE}"/CODE/

elif [ ${branch} == "26.1.0" ]; then
    git clone https://gitcode.com/ascend/MindSpeed.git
    cd MindSpeed
    git checkout 26.1.0_core_r0.12.1
    cp -r mindspeed "${WORKSPACE}"/CODE/

elif [ ${branch} == "26.0.0" ]; then
    git clone https://gitcode.com/ascend/MindSpeed.git
    cd MindSpeed
    git checkout 26.0.0_core_r0.12.1
    cp -r mindspeed "${WORKSPACE}"/CODE/
fi

echo "install MindSpeed requirements"
pip install -r requirements.txt
cd -

# source cann
source /usr/local/Ascend/ascend-toolkit/set_env.sh
# source ATB
source /usr/local/Ascend/nnal/atb/set_env.sh
# cd "${WORKSPACE}"/CODE/ci

cd "${WORKSPACE}"/CODE
echo "install MindSpeed-LLM requirements"
pip install -r requirements.txt

export PYTHONPATH=$PYTHONPATH:${WORKSPACE}/CODE
echo $PYTHONPATH
ps -ef | grep python | grep -v grep | awk '{print $2}' | xargs -r kill -9
python ci/access_control_test.py
