# MindSpeed LLM Complete NPU Dev Container

This directory provides the complete NPU development container configuration for MindSpeed-LLM. Using VS Code Dev Containers, you can edit, debug, and run UTs in an isolated environment, and perform training, inference, evaluation, and weight conversion tasks that require the Ascend NPU.

`devcontainer.json` mounts the MindSpeed-LLM repository currently open in VS Code to `/workspace/MindSpeed-LLM`. The host machine and the container share the same project code; a modification or deletion on either side is synchronized to the other side. MindSpeed, Megatron-LM, and FSDPTurbo are built into the image and placed under `/workspace`, and are not synchronized with host directories.

## Environment Composition

| Component | Default Value |
| --- | --- |
| Base image | CANN 9.0.0 / 910B / openEuler 24.03 / Python 3.11 |
| PyTorch | 2.7.1 |
| TorchNPU | 2.7.1 |
| Triton-Ascend | 3.2.1 |
| MindSpeed | `26.0.0_core_r0.12.1` |
| Megatron-LM | `core_v0.12.1` |
| FSDPTurbo | Default branch of the repository |

The container also installs torchvision, torchaudio, pytest, pytest-xdist, pytest-cov, ruff, pre-commit, pandas, safetensors, compilation tools, and common Linux debugging tools. The common model dependencies in the project's `requirements.txt` are installed automatically after the container is created.

MindSpeed-LLM and the external source dependencies are arranged in parallel under `/workspace`:

```text
/workspace/
├── MindSpeed-LLM
├── MindSpeed
├── Megatron-LM
└── FSDPTurbo
```

After the container is created, a `megatron` symbolic link is also generated in the workspace to be compatible with scripts that require the in-repo Megatron package layout.

## Prerequisites

- You must use a Linux development machine with an Ascend NPU installed; Windows Docker Desktop cannot directly pass through the Ascend NPU.
- The host machine has Docker, the NPU driver, and the firmware installed.
- `npu-smi info` runs normally on the host machine.
- VS Code has the **Dev Containers** extension installed.
- The build machine can access Huawei Cloud SWR, PyPI, Triton-Ascend PyPI, GitCode, and GitHub.
- The host machine has the following default paths:

  ```text
  /usr/local/Ascend/driver
  /usr/local/Ascend/firmware
  /usr/local/dcmi
  /usr/local/bin/npu-smi
  /etc/ascend_install.info
  /data
  ```

If the driver, firmware, DCMI, `npu-smi`, or the data directory is located elsewhere, you need to modify the corresponding `--volume` parameter in `devcontainer.json`.

## Starting and Building

The following operations assume that VS Code has opened the MindSpeed-LLM repository root directory containing the `.devcontainer` configuration.

### 1. First Build and Enter the Container

In the VS Code window where the repository root directory is already open:

1. Press `F1` or `Ctrl+Shift+P` to open the command palette.
2. Type and run **Dev Containers: Reopen in Container**.
3. If VS Code displays a "Dev Container configuration detected" notification, you can also click **Reopen in Container** directly.
4. Wait for the image build, container creation, and `postCreateCommand` initialization to complete.
5. After a successful build, VS Code automatically reloads the window; the lower-left corner should show that you are currently connected to the Dev Container.

The first build needs to pull the base image, install Python packages, and clone the three external source repositories; the time taken depends on the network environment. During the build, you can click **Show Log** in the progress notification in the lower-right corner to view detailed logs. If you do not see the notification, press `F1` and run **Dev Containers: Show Container Log**.

When initialization completes, the log displays:

```text
MindSpeed LLM complete NPU development environment is ready.
```

After opening the VS Code integrated terminal, run:

```bash
pwd
echo "${PYTHONPATH}"
npu-smi info
python3 -m pip check
```

The working directory should be `/workspace/MindSpeed-LLM`, and `npu-smi info` should be able to see the host NPU. `pip check` is used to view dependency conflicts; if a conflict is found, a warning is output, but it does not block container initialization.

### 2. Re-entering Later

After the container is created successfully, reopening the repository usually connects to the existing container automatically. If you are currently in the host environment, press `F1` and run:

```text
Dev Containers: Reopen in Container
```

VS Code reuses the existing container and image first, and does not reinstall all dependencies every time.

### 3. Rebuilding After Configuration Changes

After modifying the following, you need to press `F1` and run **Dev Containers: Rebuild and Reopen in Container**:

- `.devcontainer/Dockerfile`
- `.devcontainer/devcontainer.json`
- CANN, PyTorch, TorchNPU, or Triton-Ascend versions
- MindSpeed, Megatron-LM, or model-specific dependencies
- NPU driver and data directory mount parameters

If you suspect that old image layers or dependency caches are causing problems, run:

```text
Dev Containers: Rebuild Container Without Cache
```

A no-cache rebuild reruns all Dockerfile steps and takes significantly longer.

### 4. Exiting the Dev Container

To return to the host directory, press `F1` and run:

```text
Dev Containers: Reopen Folder Locally
```

### In-Container Build Flow

1. Pull the CANN base image.
2. Install compilation, network, and debugging tools.
3. Install PyTorch, torchvision, torchaudio, and TorchNPU.
4. Install Triton-Ascend and the testing tools.
5. Clone and install MindSpeed in editable mode.
6. Clone and install FSDPTurbo in editable mode.
7. Clone the specified version of Megatron-LM and add it to `PYTHONPATH`.
8. Create the container and mount the current workspace, logs, and host `/data`.
9. Install the `requirements.txt` of the current repository and the optional model-specific requirements.
10. Run `pip check`; if a dependency conflict is found, output a warning and continue initialization.

### Common Startup Issues

- **Docker permission error**: Confirm that the remote user can run `docker version`; if necessary, have the administrator configure the Docker user group.
- **Host directory mount failure**: Check that the Ascend paths listed in "Prerequisites" and `/data` exist, and modify the mismatched `--volume` parameters in `devcontainer.json`.
- **Base image, pip, or Git clone failure**: Check the network connectivity from the server to SWR, PyPI, GitCode, and GitHub.
- **`postCreateCommand` failure**: Find the first failed `pip install` or other command in the Container Log, fix it, and then run **Rebuild and Reopen in Container** again. Dependency conflicts reported by `pip check` only output warnings and do not cause initialization to fail.
- **Changes to the configuration have no effect**: Run **Dev Containers: Rebuild Container Without Cache**.

## NPU Passthrough

The container uses the following parameters by default:

- `--privileged`
- Host network, PID, and IPC
- 512 GB `/dev/shm` limit
- Read-only mounts of the host Ascend driver, firmware, DCMI, and `npu-smi`
- Mounts the host `/data` to the container `/data` as read-write

These permissions are used for NPU, HCCL, and distributed development, and should only be used on trusted development machines and with trusted code. `--shm-size=512g` is the shared memory limit and does not immediately occupy an equivalent amount of physical memory at container startup.

After entering the container, you can run:

```bash
npu-smi info
python3 -c "import torch, torch_npu; print(torch.__version__); print(torch.npu.is_available())"
python3 -c "import mindspeed, megatron; print('MindSpeed and Megatron are available')"
python3 -m pip check
```

## Model-Specific Dependencies

The root `requirements.txt` is always installed and covers the common model dependencies declared by the repository. Different models may still require additional Python packages, private wheels, or mutually conflicting versions, so you cannot safely hardcode the model-specific dependencies of all models into the base image at the same time.

If the target model provides an independent requirements file, set it in `devcontainer.json`:

```json
"MODEL_REQUIREMENTS_FILE": "/workspace/MindSpeed-LLM/path/to/model-requirements.txt"
```

You can also point to a file mounted under `/data`:

```json
"MODEL_REQUIREMENTS_FILE": "/data/dependencies/qwen3-requirements.txt"
```

After rebuilding the container, this file is installed after the root `requirements.txt`. Model weights and training data are not copied into the image; they should be placed on the host `/data` or use other runtime mounts instead.

## Modifying Versions

The core versions are all controlled through the `build.args` of `devcontainer.json`:

```json
"TORCH_VERSION": "2.7.1",
"TORCH_NPU_VERSION": "2.7.1",
"TRITON_ASCEND_VERSION": "3.2.1",
"MINDSPEED_BRANCH": "26.0.0_core_r0.12.1",
"MEGATRON_BRANCH": "core_v0.12.1"
```

When modifying CANN, Python, the operating system, or the chip type, you need to replace `BASE_IMAGE`. When switching to an Ubuntu image, you also need to change `OS_FAMILY` to `ubuntu`. The PyTorch, TorchNPU, Triton-Ascend, CANN, and MindSpeed/Megatron branches must be selected as a compatible combination.

FSDPTurbo directly uses the default branch of its repository and does not pin a tag or commit. Therefore, rebuilding the environment may obtain different code; if the default branch updates the PyTorch, TorchNPU, or Transformers version constraints, you need to synchronously adjust the core dependency versions in this configuration.

## Precautions

- The current configuration has no separate Docker ignore file, so Docker sends the entire repository as the build context; the build slows down significantly when the repository contains large weights or data.
- The current configuration does not use BuildKit cache mounts or persistent pip cache volumes, so it does not depend on Buildx's cache syntax, but system packages and Python packages are downloaded repeatedly during a rebuild.
- The current `devcontainer.json` sets `CONFIGURE_REPOSITORY` to `true`, and the system software sources are configured during the build. The default value `false` in the Dockerfile only takes effect when building directly without passing this parameter.
- To modify the mount parameters, you only need to rebuild the container; clearing the image cache is not necessarily required.
