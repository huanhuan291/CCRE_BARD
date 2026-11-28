import os
import shutil
import time
import yaml

import numpy as np
import torch
import torch.nn.parallel
import torch.utils.data.distributed
from tensorboardX import SummaryWriter
from torch.cuda.amp import GradScaler, autocast
from utils.utils import distributed_all_gather
import logging
from monai.data import decollate_batch

torch.backends.cudnn.benchmark = False

def dice(x, y):
    intersect = np.sum(np.sum(np.sum(x * y)))
    y_sum = np.sum(np.sum(np.sum(y)))
    if y_sum == 0:
        return 0.0
    x_sum = np.sum(np.sum(np.sum(x)))
    return 2 * intersect / (x_sum + y_sum)

class AverageMeter(object):
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = np.where(self.count > 0, self.sum / self.count, self.sum)

def train_epoch(model, loader, optimizer, scaler, epoch, loss_func, args):
    model.train()
    run_loss = AverageMeter()
    for idx, batch_data in enumerate(loader):
        start_time = time.time()
        if isinstance(batch_data, list):
            data, target = batch_data
        else:
            data, target = batch_data["image"], batch_data["label"]
        data, target = data.cuda(args.rank), target.cuda(args.rank)
        for param in model.parameters():
            param.grad = None
        with autocast(enabled=args.amp):
            logits = model(data)
            if args.deep_supervision:
                multi_target = [target]
                for i in range(1, len(logits)):
                    logits[i] = torch.nn.Upsample(scale_factor=2**(i+1))(logits[i])
                    multi_target.append(target)
                loss = loss_func(logits, multi_target)
            else:
                loss = loss_func(logits, target)
        if args.amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        if args.distributed:
            loss_list = distributed_all_gather([loss], out_numpy=True, is_valid=idx < loader.sampler.valid_length)
            run_loss.update(
                np.mean(np.mean(np.stack(loss_list, axis=0), axis=0), axis=0), n=args.batch_size * args.world_size
            )
        else:
            run_loss.update(loss.item(), n=args.batch_size)
    for param in model.parameters():
        param.grad = None
    return run_loss.avg


def train_epoch_by_iter(model, loader, optimizer, scaler, epoch, loss_func, boundary_loss_func, args, max_iter=250):
    model.train()
    run_loss = AverageMeter()
    loader_iter = iter(loader)
    for idx in range(max_iter):
        start_time = time.time()
        try:
            batch_data = next(loader_iter)
        except StopIteration:
            loader_iter = iter(loader)
            batch_data = next(loader_iter)

        
        data = batch_data["image"].cuda(args.rank)
        target = batch_data["label"].cuda(args.rank)
        target_boundary = batch_data["label_boundary"].cuda(args.rank)

        for param in model.parameters():
            param.grad = None

        with autocast(enabled=args.amp):
           
            outputs = model(data)
            seg_logits, boundary_logits = outputs[0], outputs[1]

           
            loss_seg = loss_func(seg_logits, target)

           
            boundary_pred_merged = torch.max(boundary_logits, dim=1, keepdim=True)[0]
            loss_bdy = boundary_loss_func(boundary_pred_merged, target_boundary)

        
            loss = loss_seg + args.boundary_weight * loss_bdy       

        if args.amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        if args.distributed:
            loss_list = distributed_all_gather([loss], out_numpy=True, is_valid=idx < loader.sampler.valid_length)
            run_loss.update(
                np.mean(np.mean(np.stack(loss_list, axis=0), axis=0), axis=0), n=args.batch_size * args.world_size
            )
        else:
            run_loss.update(loss.item(), n=args.batch_size)

    for param in model.parameters():
        param.grad = None

    return run_loss.avg

def val_epoch(model, loader, epoch, acc_func, args, model_inferer=None, post_label=None, post_pred=None, logger=None):
    model.eval()
    all_acc_list = []
    with torch.no_grad():
        for idx, batch_data in enumerate(loader):
            if isinstance(batch_data, list):
                data, target = batch_data
            else:
                data, target = batch_data["image"], batch_data["label"]
            data, target = data.cuda(args.rank), target.cuda(args.rank)
            with autocast(enabled=args.amp):
                if model_inferer is not None:
                    logits = model_inferer(data)
                else:
                    logits = model(data)
            if args.deep_supervision:
                logits = logits[0]
            if not logits.is_cuda:
                target = target.cpu()
            val_labels_list = decollate_batch(target)
            val_labels_convert = [post_label(val_label_tensor) for val_label_tensor in val_labels_list]
            val_outputs_list = decollate_batch(logits)
            val_output_convert = [post_pred(val_pred_tensor) for val_pred_tensor in val_outputs_list]
            acc = acc_func(y_pred=val_output_convert, y=val_labels_convert)
            acc = acc.cuda(args.rank)

            if args.distributed:
                acc_list = distributed_all_gather([acc], out_numpy=True, is_valid=idx < loader.sampler.valid_length)
                avg_acc = np.mean([np.nanmean(l) for l in acc_list])
            else:
                acc_list = acc.detach().cpu().numpy()                
                avg_acc = np.mean([np.nanmean(l) for l in acc_list])
                all_acc_list.append(avg_acc)

    avg_acc = np.mean(all_acc_list)
    return avg_acc

def save_checkpoint(model, epoch, args, filename, best_acc=0, optimizer=None, scheduler=None):
    state_dict = model.state_dict() if not args.distributed else model.module.state_dict()
    save_dict = {
        "epoch": epoch,
        "best_acc": best_acc,
        "state_dict": state_dict
    }

    if optimizer is not None:
        save_dict["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        save_dict["scheduler"] = scheduler.state_dict()
    
    torch.save(save_dict, filename)
    
    if args.rank == 0:
        print(f"Saved checkpoint to {filename}")

def run_training(
    model,
    train_loader,
    val_loader,
    optimizer,
    loss_func,
    boundary_loss_func,
    acc_func,
    args,
    model_inferer=None,
    scheduler=None,
    start_epoch=0,
    post_label=None,
    post_pred=None,
):
   
    FIXED_SAVE_PATH = os.environ.get("MODEL_DIR")
    
   
    HISTORICAL_BEST_FILENAME = "model_historical_best.pt"
    CURRENT_BEST_FILENAME = "model_current_best.pt"
    FINAL_MODEL_FILENAME = "model_final.pt"
    BEST_ACC_FILE = os.path.join(FIXED_SAVE_PATH, "best_accuracy.txt")
    

    os.makedirs(FIXED_SAVE_PATH, exist_ok=True)

    historical_best_acc = 0.0
    if os.path.exists(BEST_ACC_FILE):
        try:
            with open(BEST_ACC_FILE, 'r') as f:
                historical_best_acc = float(f.read().strip())
                if args.rank == 0:
                    print(f"Loaded historical best accuracy: {historical_best_acc:.6f}")
        except (ValueError, IOError) as e:
            if args.rank == 0:
                print(f"Warning: Failed to load historical best accuracy ({str(e)}), resetting to 0")
    
    writer = None
    if args.logdir is not None and args.rank == 0:
        writer = SummaryWriter(log_dir=args.logdir)
        if args.rank == 0:
            print("Writing Tensorboard logs to ", args.logdir)
        log_name = 'training_log_' + time.strftime('%Y-%m-%d_%H-%M-%S') + '.log'
        log_file_path = os.path.join(args.logdir, log_name)

        # Create logger
        logger = logging.getLogger('training_logger')
        logger.setLevel(logging.DEBUG)

        # File handler
        file_handler = logging.FileHandler(log_file_path)
        file_handler.setLevel(logging.DEBUG)
        formatter = logging.Formatter('[%(asctime)s][line: %(lineno)d] > %(message)s')
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        logger.info(f"Training settings: \n \
                    Model: {args.model_name} \n \
                    Dataset: {args.dataset_name} \n \
                    Seed: {args.seed} \n \
                    Category Numbers: {args.out_channels} \n \
                    Batch size: {args.batch_size} \n \
                    Learning rate: {args.optim_lr:.2e} \n \
                    Max epochs: {args.max_epochs} \n \
                    Optimizer: {args.optim_name} \n \
                    Regularization: {args.reg_weight} \n \
                    AMP: {not args.noamp} \n \
                    Warmup: {args.warmup_epochs} \n \
                    ROI: {args.roi_x, args.roi_y, args.roi_z} \n \
                    Deep supervision: {args.deep_supervision} \n \
                    Crop nums: {args.crop_nums}")
        
        if "ccre-bard" in args.model_name:
            logger.info(f"CCRE-BARD settings: \n \
                        hidden_size: {args.hidden_size} \n \
                        feature_size: {args.feature_size} \n \
                        depths: {args.depths} \n \
                        fft_nums: {args.fft_nums} \n \
                        conv_decoder: {args.conv_decoder} \n \
                        ")

        logger.info(f'Training started. Historical best accuracy: {historical_best_acc:.6f}')
        
        with open(f'{args.logdir}/args.yaml', 'w') as f:
            yaml.dump(args.__dict__, f)

    scaler = None
    if args.amp:
        scaler = GradScaler()
    val_acc_max = 0.0  
    
    for epoch in range(start_epoch, args.max_epochs):
        if args.distributed:
            train_loader.sampler.set_epoch(epoch)
            torch.distributed.barrier()
        
        epoch_time = time.time()

        if args.train_by_iter:
            train_loss = train_epoch_by_iter(
                model, train_loader, optimizer, scaler=scaler, 
                epoch=epoch, loss_func=loss_func, boundary_loss_func=boundary_loss_func, args=args, max_iter=args.iter_per_epoch
            )
        else:
            train_loss = train_epoch(
                model, train_loader, optimizer, scaler=scaler, epoch=epoch, loss_func=loss_func, boundary_loss_func=boundary_loss_func, args=args
            )
        
        if args.rank == 0:
            logger.info(
                f"Training: {epoch+1}/{args.max_epochs} loss: {train_loss:.4f}, "
                f"lr: {optimizer.state_dict()['param_groups'][0]['lr']:.2e}, "
                f"time: {time.time() - epoch_time:.2f}s"
            )
            
            
            if args.exp_mode:
        
                if args.train_by_iter:
                    processed_samples = args.batch_size * args.world_size * args.crop_nums * args.iter_per_epoch
                else:
                    processed_samples = args.batch_size * args.world_size * args.crop_nums * len(train_loader)
                
                elapsed_time = time.time() - epoch_time
                print(f"Training speed: {processed_samples / elapsed_time:.2f} samples/s")
                print(f"Processed samples: {processed_samples}")
                print(f"Epoch time: {elapsed_time:.2f}s")
                print(f"Batch size: {args.batch_size}")
                print(f"Crop nums: {args.crop_nums}")
                print(f"World size: {args.world_size}")
                
              
                gpu_mem = torch.cuda.memory_summary(device=None, abbreviated=True)
                print(gpu_mem)
        
        if args.rank == 0 and writer is not None:
            writer.add_scalar("train_loss", train_loss, epoch)
        
        b_new_best_current = False
        b_new_historical_best = False
        
        if (epoch + 1) % args.val_every == 0:
            if args.distributed:
                torch.distributed.barrier()
            
            epoch_time = time.time()
            val_avg_acc = val_epoch(
                model,
                val_loader,
                epoch=epoch,
                acc_func=acc_func,
                model_inferer=model_inferer,
                args=args,
                post_label=post_label,
                post_pred=post_pred,
                logger=logger,
            )
            
            if args.rank == 0:
                logger.info(
                    f"Validation: {epoch+1}/{args.max_epochs}, Acc: {val_avg_acc:.4f}, Time: {time.time() - epoch_time:.2f}s"
                )
                
             
                if val_avg_acc > val_acc_max:
                    logger.info(f"New current best! ({val_acc_max:.6f} --> {val_avg_acc:.6f})")
                    val_acc_max = val_avg_acc
                    b_new_best_current = True
                
              
                if val_avg_acc > historical_best_acc:
                    historical_best_acc = val_avg_acc
                    b_new_historical_best = True
                    logger.info(f"New historical best! ({historical_best_acc:.6f})")
                    
                   
                    try:
                        with open(BEST_ACC_FILE, 'w') as f:
                            f.write(str(historical_best_acc))
                        logger.info(f"Updated historical best accuracy record")
                    except IOError as e:
                        logger.error(f"Failed to update historical best accuracy: {str(e)}")
                
                if writer is not None:
                    writer.add_scalar("val_acc", val_avg_acc, epoch)
                    writer.add_scalar("val_acc_current_best", val_acc_max, epoch)
                    writer.add_scalar("val_acc_historical_best", historical_best_acc, epoch)
            
          
            if args.rank == 0 and args.save_checkpoint:
               
                save_checkpoint(
                    model, epoch, args,
                    filename=os.path.join(FIXED_SAVE_PATH, FINAL_MODEL_FILENAME),
                    best_acc=val_avg_acc,
                    optimizer=optimizer,
                    scheduler=scheduler
                )
                
             
                if b_new_best_current:
                    save_checkpoint(
                        model, epoch, args,
                        filename=os.path.join(FIXED_SAVE_PATH, CURRENT_BEST_FILENAME),
                        best_acc=val_acc_max,
                        optimizer=optimizer,
                        scheduler=scheduler
                    )
                    logger.info(f"Saved current best model to {os.path.join(FIXED_SAVE_PATH, CURRENT_BEST_FILENAME)}")
                
              
                if b_new_historical_best:
                    save_checkpoint(
                        model, epoch, args,
                        filename=os.path.join(FIXED_SAVE_PATH, HISTORICAL_BEST_FILENAME),
                        best_acc=historical_best_acc,
                        optimizer=optimizer,
                        scheduler=scheduler
                    )
                    logger.info(f"Saved historical best model to {os.path.join(FIXED_SAVE_PATH, HISTORICAL_BEST_FILENAME)}")
        
        if scheduler is not None:
            scheduler.step()

    logger.info(f"Training Finished! Best accuracy this run: {val_acc_max:.6f}, Historical best: {historical_best_acc:.6f}")

    return val_acc_max
