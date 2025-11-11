from torch.utils.data import Dataset
import torch
import os
import pickle
from problems.hcvrp.state_hcvrp import StateHCVRP
from utils.beam_search import beam_search
import math
import random
import pandas as pd
import numpy as np

class HCVRP(object):
    NAME = 'hcvrp'
    @staticmethod
    def get_costs(dataset, obj, pi, tour, acc_late,acc_lengths):


        LATE_COST_PENALTY = 1
        tour_dis_ = acc_lengths
        num_drone = len(tour)
        locs_with_start = torch.cat((dataset['depot'],dataset['charge_station'], dataset['locs']), 1)

        dis_to_dest = []
        for i in range(num_drone):
            last_visit_node, _ = torch.stack(tour[i], -1).max(-1)

            last_visit_loc = locs_with_start.gather(1, last_visit_node[:, None, None].expand(locs_with_start.size(0), 1,
                                                                                            locs_with_start.size(
                                                                                                -1))).squeeze()
            last_dis = (last_visit_loc[:,None,:] - dataset['depot']).norm(p=2, dim=-1)

            last_dis = last_dis.min(dim=1)[0]
            last_dis = last_dis[:,None]


            dis_to_dest.append(last_dis)



        dis_to_dest = torch.cat(dis_to_dest, dim=-1)
        tour_dis = tour_dis_ + dis_to_dest
        total_cost = tour_dis + LATE_COST_PENALTY * acc_late.squeeze(-1)
        if obj == 'min-max':
            total_cost, maxindex= torch.max(total_cost, dim=1)
            tour_cost = tour_dis.gather(1, maxindex[:,None].expand(tour_dis.size(0),  1)).squeeze()
            acc_late = acc_late.squeeze(-1).gather(1, maxindex[:,None].expand(tour_dis.size(0),  1)).squeeze()
            return total_cost,tour_cost,acc_late,None
        if obj == 'min-sum':
            return torch.sum(total_cost, dim=1), torch.sum(tour_dis, dim=1), torch.sum(acc_late.squeeze(-1),dim=1), None
    @staticmethod
    def make_dataset(*args, **kwargs):
        return HCVRPDataset(*args, **kwargs)

    @staticmethod
    def make_state(*args, **kwargs):
        return StateHCVRP.initialize(*args, **kwargs)

    @staticmethod
    def beam_search(input, beam_size, expand_size=None,
                    compress_mask=False, model=None, max_calc_batch_size=4096):
        assert model is not None, "Provide model"

        fixed = model.precompute_fixed(input)

        def propose_expansions(beam):
            return model.propose_expansions(
                beam, fixed, expand_size, normalize=True, max_calc_batch_size=max_calc_batch_size
            )

        state = HCVRP.make_state(
            input, visited_dtype=torch.int64 if compress_mask else torch.uint8
        )

        return beam_search(state, beam_size, propose_expansions)


def make_instance(args):
    locs,charge_station,depot,drone_count,package_weight,drone_and_battery_weight,energy_consumption_env_factor,service_time,rdys,ldts,aprs,drone_speed, *args = args
    return {
        'locs': torch.tensor(locs,dtype=torch.float),
        'charge_station': torch.tensor(charge_station,dtype=torch.float),
        'depot': torch.tensor(depot,dtype=torch.float),
        'drone_count':torch.tensor(drone_count,dtype=torch.float),
        'package_weight':torch.tensor(package_weight,dtype=torch.float),
        'drone_and_battery_weight':torch.tensor(drone_and_battery_weight,dtype=torch.float),
        'energy_consumption_env_factor':torch.tensor(energy_consumption_env_factor,dtype=torch.float),
        'service_time':torch.tensor(service_time,dtype=torch.float),
        'rdys':torch.tensor(rdys,dtype=torch.float),
        'ldts':torch.tensor(ldts,dtype=torch.float),
        'aprs':torch.tensor(aprs,dtype=torch.float),
        'drone_speed':torch.tensor(drone_speed,dtype=torch.float)
             }


class HCVRPDataset(Dataset):

    def __init__(self, filename=None,
            num_samples=10000,
            offset=0,
            cust_count = 100,
            charge_station_count = 3,
            depot_count = 2,
            drone_count = 25,
            drone_capa = 200,
            drone_speed = 10,
            drone_battery_capacity = 100,
            drone_and_battery_weight = 5,
            energy_consumption_env_factor = 0.5,
            cust_loc_range = (0,101),
            package_weight_range = (5,41),
            horizon = 480,
            service_time_range = (10,31),
            tw_ratio = 0.5,
            cust_tw_range = (30,91),
            deg_of_dy = 0.5,
            d_early_ratio=0.5,
            distribution=None):
        super(HCVRPDataset, self).__init__()

        self.data_set = []
        if filename is not None:
            assert os.path.splitext(filename)[1] == '.pkl'

            with open(filename, 'rb') as f:
                data = pickle.load(f)
            self.data = [make_instance(args) for args in data[offset:offset + num_samples]]

        else:

            data = []
            path = 'data/transportation_nodes/node.csv'
            for i in range(num_samples):


                drone_speed = 5


                # locations = pd.read_csv(path, header=0,
                #                         usecols=["Longitude", "Latitude"
                #                                  ]).values
                # locations = np.array(locations)
                # # 先一步标准化一下下
                # locations[:, 0] = locations[:, 0] - 73.5
                # dy_drone_count = int(drone_count * deg_of_drone_dy)
                sel_node_num = cust_count * 2 + charge_station_count + depot_count
                #
                # selected_points = locations[:sel_node_num, :]
                # for i in range(sel_node_num, len(locations)):
                #     r = random.randint(0, i)
                #     if r < sel_node_num:
                #         selected_points[r, :] = locations[i, :]
                #
                # nodes = torch.from_numpy(selected_points).float()
                nodes = torch.randint(*cust_loc_range, (sel_node_num, 2), dtype=torch.float)
                

                locs = nodes[:cust_count * 2, :]
                depot = nodes[cust_count * 2: cust_count * 2+depot_count,:]
                charge_station = nodes[cust_count * 2 + depot_count:, :]


                package_weight_P = torch.randint(*package_weight_range, (cust_count,1), dtype=torch.float)
                package_weight_D = - package_weight_P
                package_weight = torch.cat((package_weight_P,package_weight_D),0)
                service_time = torch.randint(*service_time_range, (cust_count*2, 1), dtype=torch.float)
                drone_and_battery_weight_ = torch.tensor(drone_and_battery_weight,dtype=torch.float)
                energy_consumption_env_factor = torch.tensor(energy_consumption_env_factor,dtype=torch.float)

                if isinstance(deg_of_dy, float):
                    is_dyn = torch.empty((cust_count,1)).bernoulli_(deg_of_dy)
                elif len(deg_of_dy) == 1:
                    is_dyn = torch.empty(deg_of_dy).bernoulli_(deg_of_dy[0])
                else:  # tuple of float
                    ratio = torch.tensor(deg_of_dy)[torch.randint(0, len(deg_of_dy), (1,), dtype=torch.int64)]
                    is_dyn = ratio[:, None].expand((cust_count, 1)).bernoulli()

                if isinstance(d_early_ratio, float):
                    is_dyn_e = torch.empty((cust_count,1)).bernoulli_(d_early_ratio)
                elif len(d_early_ratio) == 1:
                    is_dyn_e = torch.empty((cust_count,1)).bernoulli_(d_early_ratio[0])
                else:
                    ratio = torch.tensor(d_early_ratio)[
                        torch.randint(0, len(d_early_ratio), (1,), dtype=torch.int64)
                    ]
                    is_dyn_e = ratio[:,None].expand((cust_count,1)).bernoulli()

                pick_aprs = is_dyn * is_dyn_e * torch.randint(1, horizon // 3 + 1, (cust_count,1), dtype=torch.float) \
                       + is_dyn * (1 - is_dyn_e) * torch.randint(horizon // 3 + 1, 2 * horizon // 3 + 1, (cust_count,1),
                                                                 dtype=torch.float)
                del_aprs = pick_aprs
                aprs = torch.cat((pick_aprs,del_aprs),0)




                if isinstance(tw_ratio, float):
                    has_tw = torch.empty((cust_count, 1)).bernoulli_(tw_ratio)
                elif len(tw_ratio) == 1:
                    has_tw = torch.empty((cust_count, 1)).bernoulli_(tw_ratio[0])
                else:  # tuple of float
                    ratio = torch.tensor(tw_ratio)[torch.randint(0, len(tw_ratio), (1,), dtype=torch.int64)]
                    has_tw = ratio[:, None].expand((cust_count, 1)).bernoulli()

                tws_pick = (1 - has_tw) * torch.full(( cust_count, 1), horizon) \
                           + has_tw * torch.randint(*cust_tw_range, ( cust_count, 1), dtype=torch.float)
                tws_deli = (1 - has_tw) * torch.full(( cust_count, 1), horizon) \
                           + has_tw * torch.randint(*cust_tw_range, ( cust_count, 1), dtype=torch.float)
                tws = torch.cat((tws_pick, tws_deli), 0)

                #  这里要改一下，后面可能需要重新考虑depot的数量
                centroid = torch.mean(depot, dim=0)
                pick_tts = (centroid[None,None,:]- locs[:cust_count,None, :]).pow(2).sum(-1).pow(0.5)/drone_speed
                del_tts_ = (locs[:cust_count,None, :]- locs[cust_count:,None, :]).pow(2).sum(-1).pow(0.5)/drone_speed
                del_tts = pick_tts+del_tts_



                pick_rdys = has_tw[:cust_count, :] * (aprs[:cust_count, :] + torch.rand(cust_count, 1) * (horizon - torch.max(pick_tts + service_time[:cust_count, :], tws[:cust_count, :]) - aprs[:cust_count, :]))

                del_rdys = pick_rdys + del_tts
                rdys = torch.cat((pick_rdys, del_rdys), 0)

                rdys.floor_()
                ldts = rdys + tws



                ##normalize###
                loc_scl, loc_off = torch.cat((locs,charge_station,depot),0)[:,:].max().item(),torch.cat((locs,charge_station,depot),0)[:,:].min().item()
                loc_scl -= loc_off
                t_scl = ldts[:, :].max().item()

                locs -= loc_off
                locs /= loc_scl
                charge_station -= loc_off
                charge_station /= loc_scl
                depot -= loc_off
                depot /= loc_scl

                package_weight /= drone_capa
                drone_and_battery_weight_ /= drone_capa

                service_time /= t_scl
                rdys /= t_scl
                ldts /= t_scl
                aprs /= t_scl


                drone_speed = torch.tensor(drone_speed,dtype=torch.float32)
                drone_count = torch.tensor(drone_count,dtype=torch.float32)


                sample = {
                    'locs': locs,
                    'charge_station': charge_station,
                    'depot': depot,
                    'drone_count':drone_count,
                    'package_weight':package_weight,
                    'drone_and_battery_weight':drone_and_battery_weight_,
                    'energy_consumption_env_factor':energy_consumption_env_factor,
                    'service_time':service_time,
                    'rdys':rdys,
                    'ldts':ldts,
                    'aprs':aprs,
                    'drone_speed':drone_speed

                }
                data.append(sample)
            self.data = data




        self.size = len(self.data)  # num_samples

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        return self.data[idx]  # index of sampled data


