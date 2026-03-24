
# Copyright (c) Alibaba, Inc. and its affiliates.
import os
from functools import partial
from typing import Dict, List, Optional, Union

from datasets import Dataset as HfDataset

from swift.plugin import extra_callbacks
from swift.ray import RayHelper
from swift.trainers import TrainerFactory
from swift.utils import append_to_jsonl, get_logger, get_model_parameter_info, is_master, plot_images, stat_array
from ..argument import TrainArguments
from ..base import SwiftPipeline
from ..dataset import (AddLengthPreprocessor, EncodePreprocessor, IterablePackingDataset, LazyLLMDataset,
                       PackingDataset, load_dataset)
from ..dataset.loader import DatasetLoader
from ..infer import get_cached_dataset, prepare_generation_config
from .tuner import TunerMixin

logger = get_logger()


@RayHelper.worker(group=['default'])
class SwiftSft(SwiftPipeline, TunerMixin):
    args_class = TrainArguments
    args: args_class

    def __init__(self, args: Optional[Union[List[str], TrainArguments]] = None) -> None:
        super().__init__(args)
        self.train_msg = {}
        self._prepare_model_tokenizer()
        self._prepare_template()
        self._prepare_callbacks()
        self._prepare_flash_ckpt()

    @RayHelper.function(group='default')
    def _prepare_flash_ckpt(self):
        if self.args.use_flash_ckpt:
            try:
                import dlrover.trainer.torch.flash_checkpoint.hf_trainer
            except ImportError:
                raise ValueError('Please install dlrover to use flash ckpt `pip install dlrover[k8s,torch]')

    def _prepare_generation_config(self):
        args = self.args
        self.model.origin_generation_config = self.model.generation_config
        self.model.generation_config = prepare_generation_config(self.model.generation_config,
                                                                 args.get_request_config(), self.tokenizer)
        logger.info(f'model.generation_config: {self.model.generation_config}')

    @RayHelper.function(group='default')
    def _prepare_model_tokenizer(self, **kwargs):
        args = self.args
        self.model, self.processor = args.get_model_processor(**kwargs)
        if args.sequence_parallel_size > 1:
            from swift.trainers.sequence_parallel import sequence_parallel
            sequence_parallel.prepare(
                args.sequence_parallel_size, model=self.model, tokenizer=self.processor, padding_free=args.padding_free)
        if self.model is None:
            return
        if hasattr(self.model, 'hf_device_map'):
            logger.info(f'model.hf_device_map: {self.model.hf_device_map}')

        logger.info(f'model_info: {self.model.model_info}')

        self._prepare_generation_config()

    @RayHelper.function(group='default')
    def _prepare_template(self) -> None:
        args = self.args
        template = args.get_template(self.processor)
        template.set_mode('train')
        if template.use_model:
            template.model = self.model
        support_padding_free = template.support_padding_free
        if support_padding_free is None:
            support_padding_free = not args.model_meta.is_multimodal
        if (args.padding_free or args.packing) and not support_padding_free:
            raise ValueError(f'Template `{args.template}` does not support padding free or packing.')
        self.template = template

    def _get_dataset(self):
        # The random shuffling of the training set occurs in the dataloader of the trainer.
        args = self.args
        dataset_kwargs = args.get_dataset_kwargs()
        train_dataset, val_dataset = None, None
        if args.dataset:
            train_dataset, val_dataset = load_dataset(
                args.dataset,
                split_dataset_ratio=args.split_dataset_ratio,
                shuffle=args.dataset_shuffle,
                **dataset_kwargs)
        if len(args.val_dataset) > 0:
            # Loading val dataset
            dataset_kwargs.pop('interleave_prob', None)
            _, val_dataset = load_dataset(
                args.val_dataset, split_dataset_ratio=1.0, shuffle=args.val_dataset_shuffle, **dataset_kwargs)
            assert args.split_dataset_ratio == 0.
        if args.truncation_strategy == 'split':
            logger.info(f'train_dataset: {train_dataset}')
            logger.info(f'val_dataset: {val_dataset}')
        return train_dataset, val_dataset

    def _get_data_collator(self):
        args = self.args
        template = self.template
        padding_to = args.max_length if args.train_type == 'longlora' else None
        return partial(template.data_collator, padding_to=padding_to)

    def _save_val_dataset(self, val_dataset):
        args = self.args
        output_dir = getattr(args, 'output_dir', None) or getattr(args, 'save')
        if is_master() and isinstance(val_dataset, HfDataset) and not args.val_dataset:
            os.makedirs(output_dir, exist_ok=True)
            val_dataset_path = os.path.join(output_dir, 'val_dataset.jsonl')
            append_to_jsonl(val_dataset_path, val_dataset.to_list())
            logger.info(f'The split dataset from the training set will be saved at: {val_dataset_path}.')

    @RayHelper.function(group='default')
    def _prepare_dataset(self):
        args = self.args
        # Defer encoding to the training phase
        pre_process = not (hasattr(args, 'rlhf_type') and args.rlhf_type in ['grpo', 'gkd'])
        if args.cached_dataset or args.cached_val_dataset:
            assert not args.streaming, 'Cached dataset does not support streaming.'
            train_datasets, val_datasets = get_cached_dataset(self.args)
        else:
            train_datasets, val_datasets = [], []
        if args.dataset or args.val_dataset:
            train_dataset, val_dataset = self._get_dataset()
            train_dataset, val_dataset = self._encode_dataset(train_dataset, val_dataset, pre_process=pre_process)
            if train_dataset is not None:
                train_datasets.append(train_dataset)
            if val_dataset is not None:
                val_datasets.append(val_dataset)
        train_dataset = DatasetLoader._concat_datasets(train_datasets)
        val_dataset = DatasetLoader._concat_datasets(val_datasets)
        if args.truncation_strategy != 'split':
            logger.info(f'train_dataset: {train_dataset}')
            logger.info(f'val_dataset: {val_dataset}')
        datasets = [train_dataset, val_dataset]
        if not pre_process:
            return datasets
        datasets = self._post_process_datasets(datasets)
        self._show_dataset(*datasets)
        return datasets

    def _post_process_datasets(self, datasets: List) -> List:
        args = self.args
        predict_with_generate = getattr(args, 'predict_with_generate', False)

        template = self.template
        for i, dataset in enumerate(datasets):
            if dataset is None:
                continue
            if i == 1 and predict_with_generate:
                # val_dataset
                continue
            if not args.streaming and args.truncation_strategy != 'split':
                dataset = LazyLLMDataset(dataset, template.encode, strict=args.strict, random_state=args.data_seed)
            if args.packing:
                packing_dataset_cls = IterablePackingDataset if args.streaming else PackingDataset
                dataset = packing_dataset_cls(
                    template,
                    dataset,
                    num_proc=args.dataset_num_proc,
                    packing_length=args.packing_length,
                    packing_num_proc=args.packing_num_proc,
                    strict=args.strict,
                    load_from_cache_file=args.load_from_cache_file)
            elif args.streaming:
                preprocessor = EncodePreprocessor(template=template)
                dataset = preprocessor(
                    dataset,
                    num_proc=args.dataset_num_proc,
                    load_from_cache_file=args.load_from_cache_file,
                    strict=args.strict)
            datasets[i] = dataset
        return datasets


    def _save_trainer_state(self, trainer):
        training_args = trainer.args
        state = trainer.state
        if hasattr(state, 'last_model_checkpoint'):
            if self.args.create_checkpoint_symlink:
                last_checkpoint = os.path.join(self.args.output_dir, 'last')
                best_checkpoint = os.path.join(self.args.output_dir, 'best')
                if is_master():
                    os.symlink(state.last_model_checkpoint, last_checkpoint)
                    os.symlink(state.best_model_checkpoint, best_checkpoint)
                state.last_model_checkpoint = last_checkpoint
                state.best_model_checkpoint = best_checkpoint
        else:
            state.last_model_checkpoint = None
        logger.info(f'last_model_checkpoint: {state.last_model_checkpoint}')
        logger.info(f'best_model_checkpoint: {state.best_model_checkpoint}')

        # Visualization
        if is_master():
            if 'tensorboard' in training_args.report_to:
                images_dir = os.path.join(training_args.output_dir, 'images')
                logger.info(f'images_dir: {images_dir}')
                plot_images(images_dir, training_args.logging_dir, ['train/loss'], 0.9)
            if training_args.push_to_hub:
                trainer.push_to_hub()

        self.train_msg.update({
            'last_model_checkpoint': state.last_model_checkpoint,
            'best_model_checkpoint': state.best_model_checkpoint,
            'best_metric': state.best_metric,
            'global_step': state.global_step,
            'log_history': state.log_history,
            'memory': getattr(state, 'max_memory', None),
        })
        if is_master():
            jsonl_path = os.path.join(training_args.output_dir, 'logging.jsonl')
            append_to_jsonl(jsonl_path, self.train_msg, strict=False)
        return self.train_msg

    def train(self, trainer):
        logging_path = os.path.join(trainer.args.output_dir, 'logging.jsonl')
        logger.info(f'The logging file will be saved in: {logging_path}')
        try:
            trainer.train(trainer.args.resume_from_checkpoint)
        finally:
            res = self._save_trainer_state(trainer)
            if self.args.use_flash_ckpt:
                trainer.wait_latest_checkpoint(trainer.FLASH_CKPT_WAIT_TIMEOUT)

        return res

    @RayHelper.function(group='default')
    def _prepare_callbacks(self):
        from .callback import DynamicLayerActivationCallback, TrainerAdapterCallback
        args = self.args
        callbacks = []
        if args.lisa_activated_layers > 0:
            assert args.train_type == 'full', 'LISA only supports full parameter training.'
            lisa_callback = DynamicLayerActivationCallback(
                n_layers=args.lisa_activated_layers,  # Number of layers to activate
                step_interval=args.lisa_step_interval,  # Step interval to update active layers
                model=self.model)
            lisa_callback.switch_active_layers()  # Make trainable parameters printing a correct value
            callbacks.append(lisa_callback)

        if args.is_adapter and args.train_type == 'adalora':
            callbacks.append(TrainerAdapterCallback(args))
        callbacks += extra_callbacks
        self.callbacks = callbacks

        if args.early_stop_interval is not None and args.early_stop_interval > 0:
            from swift.plugin.callback import EarlyStopCallback
            self.callbacks.append(EarlyStopCallback(args.early_stop_interval))
            logger.info('You are using the default early stop callback, this is a implementation of '
                        'stopping training when the best metric showing no improvement within {} steps, '
                        'you can write a new implementation in the plugin/callback.py.')

    @staticmethod
    def _stat_dataset(dataset: Union[HfDataset, PackingDataset, LazyLLMDataset]):
        if isinstance(dataset, LazyLLMDataset):
            dataset = dataset.dataset
        if isinstance(dataset, HfDataset):
            length = dataset['length']
        else:
            length = dataset.packed_length
        _, stat_str = stat_array(length)
        logger.info(f'Dataset Token Length: {stat_str}')
        return stat_str

    def _show_dataset(self, train_dataset, val_dataset):
        args = self.args
        predict_with_generate = getattr(args, 'predict_with_generate', False)
        if is_master():
            inputs = train_dataset[0] if hasattr(train_dataset, '__len__') else next(iter(train_dataset))
            if isinstance(inputs, list):
                inputs = inputs[0]
            self.template.print_inputs(inputs)
        elif hasattr(train_dataset, '__len__'):
            # Avoid the random mismatch issue in LazyLLMDataset.
            inputs = train_dataset[0]
        if val_dataset is not None and hasattr(val_dataset, '__len__') and len(val_dataset) == 0:
            val_dataset = None
        if not args.lazy_tokenize and not args.streaming:
            self.train_msg['train_dataset'] = self._stat_dataset(train_dataset)
            if val_dataset is not None and not predict_with_generate:
                self.train_msg['val_dataset'] = self._stat_dataset(val_dataset)

    def _encode_dataset(self, train_dataset, val_dataset, pre_process=True):
        template = self.template
        args = self.args
        self._save_val_dataset(val_dataset)

        predict_with_generate = getattr(args, 'predict_with_generate', False)
        datasets = [train_dataset, val_dataset]
        if not pre_process:
            return datasets

        origin_template_model = template.model
        template.model = None  # Avoid serializing the model.
        if args.truncation_strategy == 'split':
            if (args.task_type != 'causal_lm' or template.mode != 'train' or args.use_chat_template
                    or args.model_meta.is_multimodal):
                raise ValueError(
                    '`--truncation_strategy split` is currently only supported for plain text model pretraining')
            assert not args.lazy_tokenize, '`--truncation_strategy split` does not support lazy_tokenize'

        for i, dataset in enumerate(datasets):
            if dataset is None:
                continue
            if i == 1 and predict_with_generate:
                # val_dataset
                continue
            if not args.lazy_tokenize and not args.streaming:
                # Compatible with cached_dataset, only additionally write length here.
                preprocessor_cls = EncodePreprocessor if args.truncation_strategy == 'split' else AddLengthPreprocessor
                preprocessor = preprocessor_cls(template=template)
                batch_size = 100 if args.model_meta.is_multimodal else 1000
                dataset = preprocessor(
                    dataset,
                    num_proc=args.dataset_num_proc,
                    load_from_cache_file=args.load_from_cache_file,
                    strict=args.strict,
                    batch_size=batch_size)
            datasets[i] = dataset
        template.model = origin_template_model

        return datasets

    def _create_optimizer_param_groups(self, base_lr: float) -> Optional[List[Dict]]:
        """
        为 MTP 创建参数组
        
        Returns:
            参数组列表，如果不需要自定义则返回 None
        """
        mtp_config = getattr(self.args, 'mtp_config', None)
        if not mtp_config or not isinstance(mtp_config, dict):
            return None
        
        mtp_lr_multipliers = mtp_config.get('mtp_lr_multipliers')
        if not mtp_lr_multipliers or not hasattr(self.model, 'mtp_layers'):
            return None

        param_groups = []
        tracked_param_ids = set()

        logger.info('=' * 80)
        logger.info('Configuring MTP Parameter Groups')
        logger.info('=' * 80)

        # 1. MTP Layers 和 MTP Heads（使用相同的 lr_multipliers）
        has_mtp_layers = hasattr(self.model, 'mtp_layers')
        for i, mtp_layer in enumerate(self.model.mtp_layers):
            if i >= len(mtp_lr_multipliers):
                break

            lr_multiplier = mtp_lr_multipliers[i]
            head_lr = base_lr * lr_multiplier

            # 为 mtp_layer 创建参数组
            if has_mtp_layers and i < len(self.model.mtp_layers):
                mtp_layer = self.model.mtp_layers[i]
                layer_params = [p for p in mtp_layer.parameters() if p.requires_grad]

                if layer_params:
                    param_groups.append({
                        'params': layer_params,
                        'lr': head_lr,
                        'name': f'mtp_layer_{i}'
                    })
                    tracked_param_ids.update(id(p) for p in layer_params)

                    num_params = sum(p.numel() for p in layer_params)
                    logger.info(f'  MTP Layer {i} : LR={head_lr:.2e} (×{lr_multiplier:.2f}), '
                                f'Params={num_params:,}')
        
        # 2. LM Head
        lm_head_params = [p for p in self.model.lm_head.parameters() if p.requires_grad]
        if lm_head_params:
            param_groups.append({
                'params': lm_head_params,
                'lr': base_lr,
                'name': 'lm_head'
            })
            tracked_param_ids.update(id(p) for p in lm_head_params)
            
            num_params = sum(p.numel() for p in lm_head_params)
            logger.info(f'  LM Head (t+1): LR={base_lr:.2e} (×1.00), Params={num_params:,}')
        
        # 3. Backbone
        backbone_lr_multiplier = mtp_config.get('backbone_lr_multiplier', 1.0)
        backbone_lr = base_lr * backbone_lr_multiplier
        
        backbone_params = [
            p for p in self.model.parameters() 
            if p.requires_grad and id(p) not in tracked_param_ids
        ]
        
        if backbone_params:
            param_groups.append({
                'params': backbone_params,
                'lr': backbone_lr,
                'name': 'backbone'
            })
            
            num_params = sum(p.numel() for p in backbone_params)
            logger.info(f'  Backbone: LR={backbone_lr:.2e} (×{backbone_lr_multiplier:.2f}), '
                    f'Params={num_params:,}')
        
        logger.info('=' * 80)
        
        return param_groups if param_groups else None



    def _get_trainer_kwargs(self):
        """传递参数组给 Trainer"""
        trainer_kwargs = {}
        
        # 检查是否需要自定义参数组
        mtp_config = getattr(self.args, 'mtp_config', None)
        if mtp_config and isinstance(mtp_config, dict):
            if mtp_config.get('mtp_lr_multipliers') and hasattr(self.model, 'mtp_layers'):
                base_lr = self.args.training_args.learning_rate
                param_groups = self._create_optimizer_param_groups(base_lr)
                
                if param_groups:
                    trainer_kwargs['param_groups'] = param_groups
        
        return trainer_kwargs


##删除了原有swiftsft的run方法
    @RayHelper.function(group='default')
    def run(self):
        args = self.args
        train_dataset, val_dataset = self._prepare_dataset()

        if args.task_type == 'seq_cls':
            args.problem_type = args.problem_type or getattr(self.model.config, 'problem_type', None)
            logger.info(f'args.problem_type: {args.problem_type}')
        args.save_args()

        data_collator = self._get_data_collator()
        self.model = self.prepare_model(self.args, self.model, template=self.template, train_dataset=train_dataset)


        # 更新模型的 mtp_config（训练参数优先级高于模型 config）
        mtp_config = getattr(self.args, 'mtp_config', None)
        if mtp_config and isinstance(mtp_config, dict):
            # 如果模型已有 mtp_config，将训练参数合并进去（训练参数优先）
            if hasattr(self.model.config, 'mtp_config'):
                original_config = self.model.config.mtp_config.copy()
                # 更新模型 config（训练脚本中的参数会覆盖模型 config 中的参数）
                self.model.config.mtp_config.update(mtp_config)

                logger.info('MTP Config Priority: Training Script > Model Config')
                logger.info('Updated model.config.mtp_config with training arguments:')
                for key in mtp_config:
                    old_val = original_config.get(key, 'N/A')
                    new_val = self.model.config.mtp_config[key]
                    if old_val != new_val:
                        logger.info(f'  {key}: {old_val} -> {new_val} ')
                    else:
                        logger.info(f'  {key}: {new_val}')

            else:
                # 如果模型没有 mtp_config，直接设置
                self.model.config.mtp_config = mtp_config
                logger.info('Set model.config.mtp_config from training arguments')

            # 冻结主干网络（如果配置要求）
            if mtp_config.get('freeze_main_backbone', False):
                if hasattr(self.model, 'freeze_for_mtp_training'):
                    logger.info('freeze_main_backbone=True, calling model.freeze_for_mtp_training()')
                    self.model.freeze_for_mtp_training()
                    logger.info('Successfully froze main backbone, only MTP heads will be trained')
                else:
                    logger.warning('freeze_main_backbone=True but model does not have freeze_for_mtp_training method')
            else:
                logger.info('freeze_main_backbone=False, training all parameters')

        logger.info(f'model: {self.model}')
        model_parameter_info = get_model_parameter_info(self.model)
        self.train_msg['model_parameter_info'] = model_parameter_info
        logger.info(f'model_parameter_info: {model_parameter_info}')


        # 使用 TrainerFactory 获取 Trainer 类 (会自动检测 MTP)
        trainer_cls = TrainerFactory.get_trainer_cls(args)
        trainer_kwargs = self._get_trainer_kwargs()
        
        trainer = trainer_cls(
            model=self.model,
            args=self.args.training_args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            callbacks=self.callbacks,
            template=self.template,
            **trainer_kwargs,
        )
        
        return self.train(trainer)

def sft_main(args: Optional[Union[List[str], TrainArguments]] = None):
    return SwiftSft(args).main()