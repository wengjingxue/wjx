import os
import time
import argparse
import torch


CUST_COUNT = 25
Drone_count = 5
Charge_station_count = 6
Depot_count = 5
Drone_CAPA = 100
Drone_battery_capacity = 100 #后面还得调整
Drone_and_battery_weight = 10
Energy_consumption_env_factor = 0.5
Drone_SPEED = 5
HORIZON = 480
MIN_CUST_COUNT = None
LOC_RANGE = (0,101)
Package_weigh_RANGE = (30,40)
DUR_RANGE = (10,31)
TW_RATIO = (0.25,0.5,0.75,1.0)
TW_RANGE = (30,91)
DEG_OF_DYN = (0.1,0.25,0.5,0.75)
APPEAR_EARLY_RATIO = (0.0,0.5,0.75,1.0)

def get_options(args=None):
    parser = argparse.ArgumentParser(
        description="Attention based model for solving the Travelling Salesman Problem with Reinforcement Learning")

    # Data
    parser.add_argument('--problem', default='hcvrp', help="The problem to solve")

    group = parser.add_argument_group("Data generation parameters")
    group.add_argument('--graph_size', "-n", type=int, default=CUST_COUNT)
    group.add_argument('--charge_station_count', "-l", type=int, default=Charge_station_count)
    group.add_argument('--depot_count', "-k", type=int, default=Depot_count)
    group.add_argument('--drone_count', "-m", type=int, default=Drone_count)
    group.add_argument("--drone_capa", type=int, default=Drone_CAPA)
    group.add_argument("--drone_battery_capacity", type=int, default=Drone_battery_capacity)
    group.add_argument("--drone_and_battery_weight", type=int, default=Drone_and_battery_weight)
    group.add_argument("--energy_consumption_env_factor", type=int, default=Energy_consumption_env_factor)
    group.add_argument("--drone_speed", type=int, default=Drone_SPEED)
    group.add_argument("--horizon", type=int, default=HORIZON)
    group.add_argument("--min_cust_count", type=int, default=MIN_CUST_COUNT)
    group.add_argument("--loc_range", type=int, nargs=2, default=LOC_RANGE)
    group.add_argument("--package_weight_range", type=int, nargs=2, default=Package_weigh_RANGE)
    group.add_argument("--service_time_range", type=int, nargs=2, default=DUR_RANGE)
    group.add_argument("--tw_ratio", type=float, nargs='*', default=TW_RATIO)
    group.add_argument("--tw_range", type=int, nargs=2, default=TW_RANGE)
    group.add_argument("--deg_of_dyna", type=float, nargs='*', default=DEG_OF_DYN)
    group.add_argument("--appear_early_ratio", type=float, nargs='*', default=APPEAR_EARLY_RATIO)

    parser.add_argument('--batch_size', type=int, default=512, help='Number of instances per batch during training')
    parser.add_argument('--epoch_size', type=int, default=51200, help='Number of instances per epoch during training') #1280000
    parser.add_argument('--val_size', type=int, default=10000,
                        help='Number of instances used for reporting validation performance')
    parser.add_argument('--val_dataset', type=str, default=None, help='Dataset file to use for validation')
    parser.add_argument('--obj', default='min-sum')  #['min-max', 'min-sum'] 要选择一个，不然跑不起来 ，会报错

    # Model
    parser.add_argument('--model', default='attention', help="Model, 'attention' (default) or 'pointer'")
    parser.add_argument('--embedding_dim', type=int, default=128, help='Dimension of input embedding')
    parser.add_argument('--hidden_dim', type=int, default=128, help='Dimension of hidden layers in Enc/Dec')
    parser.add_argument('--n_encode_layers', type=int, default=3,  #  3
                        help='Number of layers in the encoder/critic network')
    parser.add_argument('--tanh_clipping', type=float, default=10.,
                        help='Clip the parameters to within +- this value using tanh. '
                             'Set to 0 to not perform any clipping.')
    parser.add_argument('--normalization', default='batch', help="Normalization type, 'batch' (default) or 'instance'")

    # Training
    parser.add_argument('--lr_model', type=float, default=1e-4, help="Set the learning rate for the actor network")   #默认1e-4 1e-5
    parser.add_argument('--lr_critic', type=float, default=1e-4, help="Set the learning rate for the critic network") #默认1e-4 1e-5
    parser.add_argument('--lr_decay', type=float, default=0.995, help='Learning rate decay per epoch')                #默认0.995  0.996
    parser.add_argument('--eval_only', action='store_true', help='Set this value to only evaluate model')
    parser.add_argument('--n_epochs', type=int, default=50, help='The number of epochs to train')
    parser.add_argument('--seed', type=int, default=1234, help='Random seed to use')
    parser.add_argument('--max_grad_norm', type=float, default=3.0,
                        help='Maximum L2 norm for gradient clipping, default 1.0 (0 to disable clipping)')
    parser.add_argument('--no_cuda', action='store_true', help='Disable CUDA')
    parser.add_argument('--exp_beta', type=float, default=0.8,
                        help='Exponential moving average baseline decay (default 0.8)')
    parser.add_argument('--baseline', default='rollout',
                        help="Baseline to use: 'rollout', 'critic', 'critic_lstm',or 'exponential'. Defaults to no baseline.")
    parser.add_argument('--bl_alpha', type=float, default=0.05,
                        help='Significance in the t-test for updating rollout baseline')
    parser.add_argument('--bl_warmup_epochs', type=int, default=None,
                        help='Number of epochs to warmup the baseline, default None means 1 for rollout (exponential '
                             'used for warmup phase), 0 otherwise. Can only be used with rollout baseline.')
    parser.add_argument('--eval_batch_size', type=int, default=1024,
                        help="Batch size to use during (baseline) evaluation")
    parser.add_argument('--checkpoint_encoder', action='store_true',
                        help='Set to decrease memory usage by checkpointing encoder')
    parser.add_argument('--shrink_size', type=int, default=None,
                        help='Shrink the batch size if at least this many instances in the batch are finished'
                             ' to save memory (default None means no shrinking)')
    parser.add_argument('--data_distribution', type=str, default=None,
                        help='Data distribution to use during training, defaults and options depend on problem.')

    # Misc
    parser.add_argument('--log_step', type=int, default=50, help='Log info every log_step steps')
    parser.add_argument('--log_dir', default='logs', help='Directory to write TensorBoard information to')
    parser.add_argument('--run_name', default='run', help='Name to identify the run')
    parser.add_argument('--output_dir', default='outputs', help='Directory to write output models to')
    parser.add_argument('--epoch_start', type=int, default=0,
                        help='Start at epoch # (relevant for learning rate decay)')
    parser.add_argument('--checkpoint_epochs', type=int, default=1,
                        help='Save checkpoint every n epochs (default 1), 0 to save no checkpoints')
    parser.add_argument('--load_path', help='Path to load model parameters and optimizer state from')
    parser.add_argument('--resume', help='Resume from previous checkpoint file')
    parser.add_argument('--no_tensorboard', action='store_true', help='Disable logging TensorBoard files')
    parser.add_argument('--no_progress_bar', action='store_true', help='Disable progress bar')

    opts = parser.parse_args(args)

    opts.use_cuda = torch.cuda.is_available() and not opts.no_cuda
    opts.run_name = "{}_{}".format(opts.run_name, time.strftime("%Y%m%dT%H%M%S"))
    opts.save_dir = os.path.join(
        opts.output_dir,
        "{}_{}".format(opts.problem, opts.graph_size),
        opts.run_name
    )
    if opts.bl_warmup_epochs is None:
        opts.bl_warmup_epochs = 1 if opts.baseline == 'rollout' else 0
    assert (opts.bl_warmup_epochs == 0) or (opts.baseline == 'rollout')
    assert opts.epoch_size % opts.batch_size == 0, "Epoch size must be integer multiple of batch size!"
    return opts