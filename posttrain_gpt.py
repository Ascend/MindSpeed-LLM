# Copyright 2024 Huawei Technologies Co., Ltd.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import os
import sys

if os.environ.get("MINDSPEED_LLM_VERSION", "012") == "018":
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tests"))
from mindspeed_llm import megatron_adaptor  # noqa: F401
from mindspeed_llm.tasks.posttrain.launcher import AutoTrainer
from mindspeed_llm.training.utils import auto_coverage


@auto_coverage
def launch():
    trainer = AutoTrainer()
    trainer.train()


if __name__ == '__main__':
    launch()
