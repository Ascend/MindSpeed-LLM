---
name: mindspeed-llm-dev-guide
description: "MindSpeed-LLM development guidelines. Use when adding Python source files in the repository, adding copyright and license declarations according to the open-source directory layout."
---

# MindSpeed-LLM Development Guidelines

Before adding a `.py` file, read the `.gitcode/opensource-repo-layout.yaml` file in the repository root directory. Every new `.py` file created under a `path` with `type: source` in `directories`, or under its subdirectories, must include the following complete declaration at the top of the file. The current source code path is `mindspeed_llm/`, including any new `__init__.py` files created under this path.

```python
# Copyright 2024 Huawei Technologies Co., Ltd.
#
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
```

If the file has a shebang or an encoding declaration such as `# coding=utf-8`, keep it in the position required by Python, then add the copyright and license declaration. Keep existing non-Huawei copyright, license, and attribution statements. Before committing, confirm one by one according to the directory layout that every Python source file newly added this time includes the complete declaration.
