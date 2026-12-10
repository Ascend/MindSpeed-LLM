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

from argparse import ArgumentParser
from importlib import import_module

from mindspeed.features_manager.megatron_basic.megatron_basic import (
    MegatronBasicFeature as MindSpeedMegatronBasicFeature,
)


class MegatronBasicFeature(MindSpeedMegatronBasicFeature):
    def register_patches(self, patch_manager, args):
        try:
            import_module("megatron.training")
        except ModuleNotFoundError:
            only_mcore = True
        else:
            only_mcore = False

        self.register_mcore_basic_patches(patch_manager, args)
        if not only_mcore:
            self.register_non_mcore_basic_patches(patch_manager, args)

    def register_args(self, parser: ArgumentParser):
        super().register_args(parser)

        # When the value is 30, PTA will treat it as the default and set the watchdog timeout period to be greater than the HCCL timeout period.
        parser.set_defaults(distributed_timeout_minutes=30)

        group = parser.add_argument_group(title=self.feature_name)
        group.add_argument(
            "--stage",
            default=None,
            choices=["sft", "dpo", "ray_ppo", "ray_online_dpo", "ray_grpo"],
            help='Determine training mode',
        )
        group.add_argument('--scale-depth', type=float, default=None, help='scale-depth')
        group.add_argument(
            '--no-shared-storage', action='store_true', default=False, help='if no shared storage, set it'
        )
        # add bias
        group.add_argument(
            "--add-dense-bias", action="store_true", default=False, help='Configuration for the dense bias.'
        )
        group.add_argument(
            "--add-output-layer-bias",
            action="store_true",
            default=False,
            help='Configuration for the output layer bias.',
        )

    def register_mcore_basic_patches(self, pm, args):
        # norm patches
        from mindspeed_llm.core.transformer.custom_layers.transformer_engine import PTNorm

        pm.register_patch('megatron.core.models.gpt.gpt_layer_specs.LNImpl', PTNorm)
        pm.register_patch('megatron.core.transformer.torch_norm.WrappedTorchNorm', PTNorm)
        pm.register_patch('megatron.core.transformer.transformer_block.LayerNormImpl', PTNorm)
        pm.register_patch('megatron.core.extensions.transformer_engine.TENorm', PTNorm)

        # coalescing_manager patches
        from mindspeed.core.distributed.param_and_grad_buffer import (
            start_param_sync,
            finish_param_sync,
            start_grad_sync,
            finish_grad_sync,
        )

        pm.register_patch(
            'megatron.core.distributed.param_and_grad_buffer._ParamAndGradBucketGroup.start_param_sync',
            start_param_sync,
        )
        pm.register_patch(
            'megatron.core.distributed.param_and_grad_buffer._ParamAndGradBucketGroup.finish_param_sync',
            finish_param_sync,
        )
        pm.register_patch(
            'megatron.core.distributed.param_and_grad_buffer._ParamAndGradBucketGroup.start_grad_sync', start_grad_sync
        )
        pm.register_patch(
            'megatron.core.distributed.param_and_grad_buffer._ParamAndGradBucketGroup.finish_grad_sync',
            finish_grad_sync,
        )

        # fix param_and_grad_buffer when model having multi-bucket and MTP
        from mindspeed_llm.core.distributed.param_and_grad_buffer import param_and_grad_buffer_init

        pm.register_patch(
            'megatron.core.distributed.param_and_grad_buffer._ParamAndGradBuffer.__init__', param_and_grad_buffer_init
        )

        # fix duplicate all-gather
        from mindspeed.core.optimizer.fix_duplicate_allgather import start_param_sync as start_ddp_param_sync
        from mindspeed.core.optimizer.fix_duplicate_allgather import step_with_ready_grads_distrib_opti_wrapper
        from mindspeed.core.optimizer.fix_duplicate_allgather import get_megatron_optimizer_wrapper

        pm.register_patch(
            'megatron.core.distributed.distributed_data_parallel.DistributedDataParallel.start_param_sync',
            start_ddp_param_sync,
        )
        pm.register_patch(
            'megatron.core.optimizer.distrib_optimizer.DistributedOptimizer.step_with_ready_grads',
            step_with_ready_grads_distrib_opti_wrapper,
        )
        pm.register_patch('megatron.core.optimizer.get_megatron_optimizer', get_megatron_optimizer_wrapper)

        from mindspeed.core.optimizer.distrib_optimizer import (
            distributed_optimizer_checkpoint_init_wrapper,
            restore_optimizer_parameter_state_wrapper,
        )

        pm.register_patch(
            "megatron.core.optimizer.distrib_optimizer.DistributedOptimizer.__init__",
            distributed_optimizer_checkpoint_init_wrapper,
        )
        pm.register_patch(
            "megatron.core.optimizer.distrib_optimizer.DistributedOptimizer._set_main_param_and_optimizer_states",
            restore_optimizer_parameter_state_wrapper,
        )

        # Currently, it is not supported to Cast shard fp32 main params to fp8 model params
        from mindspeed.core.fp8_utils import quantize_param_shard

        pm.register_patch('megatron.core.fp8_utils.quantize_param_shard', quantize_param_shard)

        # fix count_zeros in ChainedOptimizer for core_r0.12.1.
        from mindspeed.core.megatron_basic.count_zero_fix import step

        pm.register_patch('megatron.core.optimizer.optimizer.ChainedOptimizer.step', step)

        from mindspeed_llm.core import TransformerLayer

        pm.register_patch('megatron.core.transformer.transformer_layer.TransformerLayer', TransformerLayer)

        from mindspeed_llm.core.transformer.transformer_layer import CustomTransformerLayerSubmodules

        pm.register_patch(
            'megatron.core.transformer.transformer_layer.TransformerLayerSubmodules', CustomTransformerLayerSubmodules
        )

    def register_non_mcore_basic_patches(self, pm, args):
        # args parser patch
        from mindspeed_llm.training.utils import print_args_wrapper
        from mindspeed_llm.training.arguments import validate_args_v2_decorator, parse_args_decorator
        from mindspeed_llm.core.transformer.transformer_config import transformer_config_post_init_wrapper

        pm.register_patch('megatron.training.arguments.parse_args', parse_args_decorator)
        pm.register_patch('megatron.training.arguments.validate_args', validate_args_v2_decorator)
        pm.register_patch('megatron.training.arguments._print_args', print_args_wrapper)
        pm.register_patch('megatron.training.yaml_arguments.validate_yaml', validate_args_v2_decorator)
        pm.register_patch('megatron.training.yaml_arguments._print_args', print_args_wrapper)
        pm.register_patch(
            "megatron.core.transformer.transformer_config.TransformerConfig.__post_init__",
            transformer_config_post_init_wrapper,
        )

        # initialization patches
        from mindspeed.core.megatron_basic.megatron_basic import (
            _set_cuda_rng_state,
            _compile_dependencies,
            get_device_wrapper,
        )

        pm.register_patch('megatron.core.tensor_parallel.random._set_cuda_rng_state', _set_cuda_rng_state)
        pm.register_patch('megatron.training.initialize._compile_dependencies', _compile_dependencies)
        pm.register_patch('megatron.training.dist_signal_handler.get_device', get_device_wrapper)

        from mindspeed.core.megatron_basic.megatron_basic import get_device_arch_version

        pm.register_patch('megatron.training.utils.get_device_arch_version', get_device_arch_version)
