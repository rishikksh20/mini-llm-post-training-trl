"""Full SFT with TRL, explicit labels and TensorBoard."""
from pathlib import Path
import json, os
from math import isfinite
from common import gpu_check, read_json, versions, write_json
from common.config import load_config, parser, prepared_manifest
from common.model import load_base, load_checkpoint, report_backends, sync

def find_resume_checkpoint(output_dir):
    from transformers.trainer_utils import sort_checkpoints

    for path in reversed(sort_checkpoints(str(output_dir))):
        checkpoint = Path(path)
        try:
            state = read_json(checkpoint / 'trainer_state.json')
            step = state.get('global_step')
            required = ('config.json', 'optimizer.pt', 'scheduler.pt', 'scaler.pt', 'rng_state.pth')
            weights = checkpoint / 'model.safetensors'
            index = checkpoint / 'model.safetensors.index.json'
            has_weights = weights.is_file() or (index.is_file() and all(
                (checkpoint / filename).is_file()
                for filename in read_json(index)['weight_map'].values()))
            if (checkpoint.name == f'checkpoint-{step}' and has_weights
                    and all((checkpoint / filename).is_file() for filename in required)):
                return path, step
        except (FileNotFoundError, json.JSONDecodeError, KeyError, AttributeError):
            pass
        print(f'Skipping incomplete checkpoint: {checkpoint}', flush=True)
    raise ValueError(f'No complete trainer checkpoint in {output_dir}')

def main():
    import torch
    from datasets import load_from_disk
    from transformers import AutoConfig, AutoTokenizer, TrainerCallback, set_seed
    from trl import SFTConfig, SFTTrainer
    from torch.utils.tensorboard import SummaryWriter
    from .collator import MaskedCollator
    p=parser(__doc__); p.add_argument('--steps',type=int); p.add_argument('--output')
    start = p.add_mutually_exclusive_group()
    start.add_argument('--resume', action='store_true')
    start.add_argument('--init-from', type=Path, help='Start a new schedule from compatible checkpoint weights')
    a=p.parse_args()
    c=load_config(a.config); prep,m=prepared_manifest(c)
    t = c.get('training')
    if not isinstance(t, dict):
        raise ValueError('training must be a YAML mapping')
    t = t.copy()
    for name in ('micro_batch', 'grad_accum', 'logging_steps', 'eval_steps', 'save_steps', 'save_total_limit'):
        if type(t.get(name)) is not int or t[name] < 1:
            raise ValueError(f'training.{name} must be a positive integer')
    for name in ('epochs', 'learning_rate'):
        value = t.get(name)
        if type(value) not in (int, float) or not isfinite(value) or value <= 0:
            raise ValueError(f'training.{name} must be positive and finite')
    t.setdefault('gradient_checkpointing', True)
    if type(t['gradient_checkpointing']) is not bool:
        raise ValueError('training.gradient_checkpointing must be a boolean')
    if c.get('weight_dtype', 'float32') != 'float32':
        raise ValueError('FP16 AMP requires weight_dtype: float32 for the trainable parameters')
    # The stopping step does not change the schedule used by the trainer.
    stop_after = t.pop('stop_after', None)
    if a.steps is not None:
        stop_after = None
    steps = t['max_steps'] if a.steps is None else a.steps
    if type(steps) is not int or steps < -1 or steps == 0:
        raise ValueError('max_steps must be -1 for epoch mode or a positive integer')
    if stop_after is not None and (type(stop_after) is not int or not 0 < stop_after <= steps):
        raise ValueError('training.stop_after must be a positive integer at or below training.max_steps')
    out=Path(a.output or c['output_dir']); out.mkdir(parents=True,exist_ok=True)
    gpu_check(); set_seed(c['seed'])
    run={'prepared_manifest':m,'training':t,'max_steps':steps,'weight_dtype':'float32',
         'precision':'fp16','attention':c['attn_implementation'],'versions':versions(),
         'init_from': str(a.init_from.resolve()) if a.init_from else None}
    if a.resume:
        previous = read_json(out/'run_config.json') if (out/'run_config.json').is_file() else {}
        run['init_from'] = previous.get('init_from')
        if previous != run:
            raise ValueError('Resume requires the same FP16 run, prepared data, config and package versions. '
                             'Use --init-from with a fresh output directory to start from older weights.')
        resume, resume_step = find_resume_checkpoint(out)
        if stop_after is not None and resume_step >= stop_after:
            raise ValueError(f'Checkpoint step {resume_step} already reached training.stop_after ({stop_after})')
        print(f'Resuming from {resume}', flush=True)
    else:
        if any(out.iterdir()): raise ValueError('Output not empty: choose a fresh --output')
        resume=None
    tok=AutoTokenizer.from_pretrained(prep/'tokenizer',trust_remote_code=True)
    data=load_from_disk(str(prep/'dataset'))
    model = (load_checkpoint(a.init_from, tok, torch.float32, c['attn_implementation'])
             if a.init_from else load_base(c, prep, m, tok))
    if a.init_from:
        base_config = AutoConfig.from_pretrained(c['model'], revision=m['model_sha'], trust_remote_code=True)
        for key in ('model_type', 'hidden_size', 'intermediate_size', 'vocab_size', 'layer_types',
                    'num_attention_heads', 'num_key_value_heads', 'head_dim'):
            if getattr(model.config, key, None) != getattr(base_config, key, None):
                raise ValueError(f'--init-from checkpoint does not match the configured base model: {key}')
    if c['max_length'] > model.config.max_position_embeddings:
        raise ValueError('max_length exceeds the model context')
    report_backends(model)
    collator=MaskedCollator(tok.pad_token_id)
    sample=data['train'][0]; assert collator([sample])['labels'][0].tolist()==sample['labels']
    assert all(p.requires_grad for p in model.parameters())
    print('Trainable parameters:',sum(p.numel() for p in model.parameters()),'dtype:',next(model.parameters()).dtype)
    class StopAtStep(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step >= stop_after:
                control.should_training_stop = True
                control.should_save = True
            return control

    class MemoryLogger(TrainerCallback):
        def on_train_begin(self,args,state,control,**kw):
            torch.cuda.reset_peak_memory_stats(); self.writer=SummaryWriter(str(out/'tensorboard-memory'))
        def on_log(self,args,state,control,logs=None,**kw):
            item=dict(logs or {},step=state.global_step,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
            with (out/'metrics.jsonl').open('a') as f: f.write(json.dumps(item,default=str)+'\n')
            for key in ('peak_allocated_gib','peak_reserved_gib'): self.writer.add_scalar('gpu/'+key,item[key],state.global_step)
            self.writer.flush()
        def on_train_end(self,args,state,control,**kw): self.writer.close()
    os.environ["TENSORBOARD_LOGGING_DIR"]=str(out/"tensorboard")
    args=SFTConfig(output_dir=str(out),run_name=out.name,
        max_length=c['max_length'],packing=False,padding_free=False,dataset_kwargs={'skip_prepare_dataset':True},
        assistant_only_loss=False,completion_only_loss=False,loss_type='nll',
        per_device_train_batch_size=t['micro_batch'],per_device_eval_batch_size=1,
        gradient_accumulation_steps=t['grad_accum'],learning_rate=t['learning_rate'],optim=t['optim'],
        weight_decay=0.01,max_grad_norm=1.0,lr_scheduler_type='cosine',warmup_steps=0.03,
        bf16=False,fp16=True,tf32=False,gradient_checkpointing=t['gradient_checkpointing'],
        gradient_checkpointing_kwargs={'use_reentrant':False},
        use_cache=False,use_liger_kernel=False,num_train_epochs=t['epochs'],max_steps=steps,
        logging_steps=t['logging_steps'],logging_first_step=True,logging_nan_inf_filter=False,
        eval_strategy='steps',eval_steps=t['eval_steps'],prediction_loss_only=True,
        save_strategy='steps',save_steps=t['save_steps'],save_total_limit=t['save_total_limit'],save_only_model=False,
        report_to=['tensorboard'],seed=c['seed'],data_seed=c['seed'],remove_unused_columns=False,dataloader_num_workers=0)
    callbacks = [MemoryLogger()]
    if stop_after is not None:
        callbacks.append(StopAtStep())
        print(f'Stopping at step {stop_after} on the {steps}-step schedule', flush=True)
    trainer=SFTTrainer(model=model,args=args,train_dataset=data['train'],eval_dataset=data['validation'],processing_class=tok,data_collator=collator,callbacks=callbacks)
    batch = collator([data['train'][index] for index in range(min(2, len(data['train'])))])
    assert (batch['labels'][batch['attention_mask']==0]==-100).all()
    assert (batch['labels']==tok.eos_token_id).any(), 'EOS missing from labels'
    write_json(out/'run_config.json',run)
    try:
        result=trainer.train(resume_from_checkpoint=resume)
        write_json(out/'train_metrics.json',result.metrics)
        write_json(out/'eval_metrics.json',trainer.evaluate())
    except torch.cuda.OutOfMemoryError:
        print('CUDA OOM. Exit process; lower max_length and reprepare, or change optimizer/weight_dtype. Do not reuse partial run as a controlled baseline.')
        raise
    sync(trainer.model,tok)
    trainer.save_model(str(out/'final')); tok.save_pretrained(out/'final')
    write_json(out/'final/sft_provenance.json',{'prepared_manifest':m,'run':run,'step':trainer.state.global_step})
    write_json(out/'log_history.json',trainer.state.log_history)
    print('Final:',out/'final')
if __name__=='__main__': main()
