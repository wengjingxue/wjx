import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import math
from typing import NamedTuple
from utils.tensor_functions import compute_in_batches

from nets.graph_encoder import GraphAttentionEncoder
from torch.nn import DataParallel
from utils.beam_search import CachedLookup
from utils.functions import sample_many
import copy
import random


def set_decode_type(model, decode_type):
    if isinstance(model, DataParallel):
        model = model.module
    model.set_decode_type(decode_type)

from dataclasses import dataclass, replace
from typing import Optional, Any

@dataclass
class AttentionModelFixed:
    """
    Context for AttentionModel decoder that is fixed during decoding so can be precomputed/cached
    This class allows for efficient indexing of multiple Tensors at once
    """
    node_embeddings: torch.Tensor
    context_node_projected: torch.Tensor
    glimpse_key: torch.Tensor
    glimpse_val: torch.Tensor
    logit_key: torch.Tensor

    def __getitem__(self, key):
        if torch.is_tensor(key) or isinstance(key, slice):
            return AttentionModelFixed(
                node_embeddings=self.node_embeddings[key],
                context_node_projected=self.context_node_projected[key],
                glimpse_key=self.glimpse_key[:, key],  # dim 0 are the heads
                glimpse_val=self.glimpse_val[:, key],  # dim 0 are the heads
                logit_key=self.logit_key[key]
            )
        raise NotImplementedError("Only tensor and slice indexing supported")


class AttentionModel(nn.Module):

    def __init__(self,
                 embedding_dim,
                 hidden_dim,
                 obj,
                 num_drone_,
                 problem,
                 n_encode_layers=2,
                 tanh_clipping=10.,
                 mask_inner=True,
                 mask_logits=True,
                 normalization='batch',
                 n_heads=8,
                 checkpoint_encoder=False,
                 shrink_size=None):
        super(AttentionModel, self).__init__()

        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.obj = obj
        self.n_encode_layers = n_encode_layers
        self.decode_type = None
        self.temp = 1.0
        self.is_hcvrp = problem.NAME == 'hcvrp'
        self.feed_forward_hidden = 512

        self.tanh_clipping = tanh_clipping

        self.mask_inner = mask_inner
        self.mask_logits = mask_logits

        self.problem = problem
        self.n_heads = n_heads
        self.checkpoint_encoder = checkpoint_encoder
        self.shrink_size = shrink_size
        self.num_drone = num_drone_
        if self.is_hcvrp:
            step_context_dim = embedding_dim

            self.FF_drone_1 = nn.Sequential(
                nn.Linear(self.embedding_dim*2, self.embedding_dim),
                nn.Linear(self.embedding_dim, self.feed_forward_hidden),
                nn.ReLU(),
                nn.Linear(self.feed_forward_hidden, 1)
            ) if self.feed_forward_hidden > 0 else nn.Linear(self.embedding_dim, self.embed_dim)



            self.drone1_embed= nn.Linear(4, self.embedding_dim)


            self.select_embed = nn.Linear(self.embedding_dim, 1)

            self.init_embed_charge_station = nn.Linear(7, embedding_dim)
            self.init_embed_depot = nn.Linear(7, embedding_dim)
            self.init_embed_pick = nn.Linear(7, embedding_dim)  # the node_dim for embed_pick is 4, x,y,p,d ?
            self.init_embed_delivery = nn.Linear(7, embedding_dim)
            self.init_embed_ret = nn.Linear(2 * embedding_dim, embedding_dim)




        self.embedder = GraphAttentionEncoder(
            n_heads=n_heads,
            embed_dim=embedding_dim,
            n_layers=self.n_encode_layers,
            normalization=normalization
        )

        # For each node we compute (glimpse key, glimpse value, logit key) so 3 * embedding_dim
        self.project_node_embeddings = nn.Linear(embedding_dim, 3 * embedding_dim, bias=False)
        self.project_fixed_context = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.drone_path_embed = nn.Sequential(
                nn.Linear(self.embedding_dim, self.embedding_dim),
                nn.Linear(self.embedding_dim, self.feed_forward_hidden),
                nn.ReLU(),
                nn.Linear(self.feed_forward_hidden, self.embedding_dim)
            )
        self.project_step_context = nn.Linear(step_context_dim+4, embedding_dim, bias=False)
        assert embedding_dim % n_heads == 0
        # Note n_heads * val_dim == embedding_dim so input to project_out is embedding_dim
        self.project_out = nn.Linear(embedding_dim, embedding_dim, bias=False)

    def set_decode_type(self, decode_type, temp=None):
        self.decode_type = decode_type
        if temp is not None:  # Do not change temperature if not provided
            self.temp = temp

    def forward(self, input, return_pi=False):
        """
        :param input: (batch_size, graph_size, node_dim) input node features or dictionary with multiple tensors
        :param return_pi: whether to return the output sequences, this is optional as it is not compatible with
        using DataParallel as the results may be of different lengths on different GPUs
        :return:
        """
        # embeddings: [batch_size, graph_size+1, embed_dim]
        if self.checkpoint_encoder:
            embeddings, _ = checkpoint(self.embedder, self._init_embed(
                input))  # self._init_embed(input): [batch_size, graph_size+1, embed_dim]
        else:
            embeddings, _ = self.embedder(self._init_embed(input))
# input 里面是 depot, loc, demand, capacity
        _log_p, log_p_drone, pi, drone_list, tour, acc_late, acc_lengths = self._inner(input, embeddings)  # _log_p: [batch_size, graph_size+1, graph_size+1], pi:[batch_size, graph_size+1]

        cost,tour_cost,late_cost,mask = self.problem.get_costs(input, self.obj, pi, tour, acc_late,acc_lengths)  # mask is None, cost:[batch_size]

        # Log likelyhood is calculated within the model since returning it per action does not work well with
        # DataParallel since sequences can be of different lengths
        ll, ll_drone = self._calc_log_likelihood(_log_p, log_p_drone, pi, mask, drone_list)  # [batch_size]
        if return_pi:
            return cost, tour_cost,late_cost,ll, ll_drone, pi

        return cost, tour_cost,late_cost,ll, ll_drone

    def beam_search(self, *args, **kwargs):
        return self.problem.beam_search(*args, **kwargs, model=self)

    def precompute_fixed(self, input):
        embeddings, _ = self.embedder(self._init_embed(input))
        # Use a CachedLookup such that if we repeatedly index this object with the same index we only need to do
        # the lookup once... this is the case if all elements in the batch have maximum batch size
        return CachedLookup(self._precompute(embeddings))

    def propose_expansions(self, beam, fixed, expand_size=None, normalize=False, max_calc_batch_size=4096):
        # First dim = batch_size * cur_beam_size
        log_p_topk, ind_topk = compute_in_batches(
            lambda b: self._get_log_p_topk(fixed[b.ids], b.state, k=expand_size, normalize=normalize),
            max_calc_batch_size, beam, n=beam.size()
        )

        assert log_p_topk.size(1) == 1, "Can only have single step"
        # This will broadcast, calculate log_p (score) of expansions
        score_expand = beam.score[:, None] + log_p_topk[:, 0, :]

        # We flatten the action as we need to filter and this cannot be done in 2d
        flat_action = ind_topk.view(-1)
        flat_score = score_expand.view(-1)
        flat_feas = flat_score > -1e10  # != -math.inf triggers

        # Parent is row idx of ind_topk, can be found by enumerating elements and dividing by number of columns
        flat_parent = torch.arange(flat_action.size(-1), out=flat_action.new()) / ind_topk.size(-1)

        # Filter infeasible
        feas_ind_2d = torch.nonzero(flat_feas)

        if len(feas_ind_2d) == 0:
            # Too bad, no feasible expansions at all :(
            return None, None, None

        feas_ind = feas_ind_2d[:, 0]

        return flat_parent[feas_ind], flat_action[feas_ind], flat_score[feas_ind]

    def _calc_log_likelihood(self, _log_p, _log_p_drone, a, mask, drone_list):  # a is pi
        

        log_p = _log_p.gather(2, torch.tensor(a).unsqueeze(-1)).squeeze(-1)
        # 使用与 _log_p_drone 相同的设备
        log_p_drone = _log_p_drone.gather(2,torch.tensor(drone_list, device=_log_p_drone.device).unsqueeze(-1)).squeeze(-1)

        # Optional: mask out actions irrelevant to objective so they do not get reinforced
        if mask is not None:
            log_p[mask] = 0
            log_p_drone[mask] = 0
        assert (log_p > -1000).data.all(), "Logprobs should not be -inf, check sampling procedure!"
        assert (log_p_drone > -1000).data.all(), "Logprobs should not be -inf, check sampling procedure!"

        # Calculate log_likelihood
        return log_p.sum(1), log_p_drone.sum(1)  # [batch_size]

    def _init_embed(self, input):


        START_FEATURE_SIZE = 7

        cus = input['locs']
        package_weight = input['package_weight']
        rdys = input['rdys']
        ldts = input['ldts']
        service_time = input['service_time']
        aprs = input['aprs']
        batch_size = cus.size(0)

        charge_station = input['charge_station'] # 512*drone_num*2
        cus_num = int(cus.size(1)/2)

        # feature of depot
        depot = input['depot']
        depot_feature = torch.zeros((batch_size, depot.size(1), START_FEATURE_SIZE), device=charge_station.device)
        depot_feature[:, :, :2] = depot
        depot_feature[:, :, 4] = 1

        # feature of charge station
        charge_station_feature = torch.zeros((batch_size, charge_station.size(1), START_FEATURE_SIZE),device=charge_station.device)
        charge_station_feature[:,:,:2] = charge_station
        charge_station_feature[:,:,4] = 1

        # feature of pickup
        pick_feature = torch.cat((cus[:,:cus_num,:],package_weight[:,:cus_num,:],rdys[:,:cus_num,:],ldts[:,:cus_num,:],service_time[:,:cus_num,:],aprs[:,:cus_num,:]),-1)
        # feature of delivery
        delivery_feature = torch.cat((cus[:,cus_num:,:],package_weight[:,cus_num:,:],rdys[:,cus_num:,:],ldts[:,cus_num:,:],service_time[:,cus_num:,:],aprs[:,:cus_num,:]),-1)

        depot = self.init_embed_depot(depot_feature)
        embed_charge_station = self.init_embed_charge_station(charge_station_feature)
        embed_pick = self.init_embed_pick(pick_feature)
        embed_delivery = self.init_embed_delivery(delivery_feature)


        return torch.cat([ depot,embed_charge_station,embed_pick, embed_delivery], 1)

    def select_drone(self, state,  embeddings):
        current_node = state.get_current_node()
        tour_dis = state.lengths[:,:,None]
        cur_time = state.drone_cur_time
        cur_energy = state.drone_remain_energy
        cur_capacity = state.drone_rema_capa

        batch_size, _, embed_dim = embeddings.size()
        _, num_drone = current_node.size()

        crrent_loc_embedding = embeddings.gather(1,current_node[:, :, None].expand(embeddings.size(0), num_drone, embeddings.size(-1)))

        # drone embedding
        drone_FF = []
        for i in range(num_drone):
            drone = self.drone1_embed(torch.cat((tour_dis[:, i, :], cur_time[:, i, :],cur_energy[:,i,:],cur_capacity[:,i,:]), -1))
            drone_context = torch.cat((drone, crrent_loc_embedding[:,i,:]), -1)
            drone_FF_= self.FF_drone_1(drone_context)[:,None,:]

            drone_FF.append(drone_FF_)
        v_context = torch.cat(drone_FF ,-1).squeeze()

        # 标记无处可去的车辆，选择车的时候不要选该车辆
        drone_mask = state.get_drone_mask(num_drone)
        v_context[drone_mask] = -math.inf

        log_drone = F.log_softmax(v_context, dim=1)


        if self.decode_type == "greedy":
            drone = torch.max(F.softmax(v_context, dim=1), dim=1)[1]
        elif self.decode_type == "sampling":
            drone = F.softmax(v_context, dim=1).multinomial(1).squeeze(-1)

        return drone, log_drone


    def _inner(self, input, embeddings):
        # input: [batch_size, graph_size, node_dim], node_dim=2, location
        # embeddings: [batch_size, graph_size+1, embed_dim]
        state = self.problem.make_state(input)  # 初始化状态
        current_node = state.get_current_node()
        batch_size, num_drone = current_node.size()
        depot_num = input['depot'].size(1)
        charge_station_num = input['charge_station'].size(1)

        outputs = []
        outputs_drone = []
        sequences = []
        tour=[[] for _ in range(num_drone)]

        # Compute keys, values for the glimpse and keys for the logits once as they can be reused in every step
        fixed = self._precompute(
            embeddings)  # embeddings, context_node_project(graph_embed), glimpse_key, glimpse_val, logits_key

        j = 0
        drone_list = []
        while not (self.shrink_size is None and state.all_finished()):
            drone, log_p_drone = self.select_drone(state, embeddings)  # [batch_size, 1]
            drone_list.append(drone.tolist())
            drone_path = state.get_path_context(drone)
            drone_path_context = self.drone_path_embed(drone_path)[:,None,:]

            if self.shrink_size is not None:
                unfinished = torch.nonzero(state.get_finished() == 0)
                if len(unfinished) == 0:
                    break
                unfinished = unfinished[:, 0]
                # Check if we can shrink by at least shrink_size and if this leaves at least 16
                # (otherwise batch norm will not work well and it is inefficient anyway)
                if 16 <= len(unfinished) <= state.ids.size(0) - self.shrink_size:
                    # Filter states
                    state = state[unfinished]
                    fixed = fixed[unfinished]
            log_p, mask, non_cus_index, need_charge = self._get_log_p(fixed, state, drone,depot_num, charge_station_num,drone_path_context)  # log_p: [batch_size, num_step, graph_size], mask:[batch_size, num_step, graph_size]

            # Select the indices of the next nodes in the sequences, result (batch_size) long
            selected = self._select_node(log_p.exp()[:, 0, :], mask[:, 0, :], state, drone, sequences)  # Squeeze out steps dimension

            state = state.update(selected, drone, non_cus_index,need_charge,depot_num, charge_station_num,input['drone_and_battery_weight'],input['energy_consumption_env_factor'])
            state = state.update_path_context(selected,drone,embeddings)
            # Now make log_p, selected desired output size by 'unshrinking'
            if self.shrink_size is not None and state.ids.size(0) < batch_size:
                log_p_, selected_ = log_p, selected
                log_p = log_p_.new_zeros(batch_size, *log_p_.size()[1:])
                selected = selected_.new_zeros(batch_size)

                log_p[state.ids[:, 0]] = log_p_
                selected[state.ids[:, 0]] = selected_
            # Collect output of step
            outputs.append(log_p[:, 0, :])
            outputs_drone.append(log_p_drone)

            sequences.append(selected[torch.arange(batch_size), drone])
            for i in range(num_drone):
                tour[i].append(selected[:, i])

            j += 1
        drone_list = torch.tensor(drone_list).transpose(0, 1)
        acc_late = state.get_acc_late()
        acc_lengths = state.get_acc_lengths()
        # output:[batch_size, solu_len, graph_size+1], sequences: [batch_size, tour_len]
        return torch.stack(outputs, 1), torch.stack(outputs_drone, 1), torch.stack(sequences, -1).squeeze(-2), drone_list, \
               tour,acc_late,acc_lengths

    def sample_many(self, input, batch_rep=1, iter_rep=1):
        """
        :param input: (batch_size, graph_size, node_dim) input node features
        :return:
        """
        # Bit ugly but we need to pass the embeddings as well.
        # Making a tuple will not work with the problem.get_cost function
        # print('input', input)

        return sample_many(
            lambda input: self._inner(*input),  # Need to unpack tuple into arguments
            lambda input, pi, tour, acc_late,acc_lengths: self.problem.get_costs(input[0], self.obj, pi, tour, acc_late,acc_lengths),  # Don't need embeddings as input to get_costs
            (input, self.embedder(self._init_embed(input))[0]),  # Pack input with embeddings (additional input)
            batch_rep, iter_rep
        )

    def _select_node(self, probs, mask, state, drone, sequences):  # probs, mask: [batch_size, graph_size]
        assert (probs == probs).all(), "Probs should not contain any nans"

        selected = (state.get_current_node()).clone()
        batch_size, _ = (state.get_current_node()).size()

        if self.decode_type == "greedy":
            _, selected[torch.arange(batch_size), drone] = probs.max(1)
            assert not mask.gather(-1,selected[torch.arange(batch_size), drone].unsqueeze(-1)).data.any(), "Decode greedy: infeasible action has maximum probability"

        elif self.decode_type == "sampling":
            selected[torch.arange(batch_size), drone] = probs.multinomial(1).squeeze(
                1)  # [batch_size]

            # Check if sampling went OK, can go wrong due to bug on GPU
            # See https://discuss.pytorch.org/t/bad-behavior-of-multinomial-function/10232
            while mask.gather(-1, selected[torch.arange(batch_size), drone].unsqueeze(-1)).data.any():
                print('Sampled bad values, resampling!')
                selected[torch.arange(batch_size), drone] = probs.multinomial(1).squeeze(1)

        else:
            assert False, "Unknown decode type"
        return selected

    def _precompute(self, embeddings, num_steps=1):
        # embeddings: [batch_size, graph_size+1, embed_dim]

        # The fixed context projection of the graph embedding is calculated only once for efficiency
        graph_embed = embeddings.mean(1)  # [batch_size, embed_dim] # meanpooling
        # fixed context = (batch_size, 1, embed_dim) to make broadcastable with parallel timesteps
        fixed_context = self.project_fixed_context(graph_embed)[:, None, :]

        # The projection of the node embeddings for the attention is calculated once up front
        # glimpse_key_fixed size is torch.Size([batch_size, 1, graph_size+1, embed_dim])
        glimpse_key_fixed, glimpse_val_fixed, logit_key_fixed = \
            self.project_node_embeddings(embeddings[:, None, :, :]).chunk(3,
                                                                          dim=-1)  # split tensor to three parts in dimension 1

        # No need to rearrange key for logit as there is a single head
        fixed_attention_node_data = (  # make multihead
            self._make_heads(glimpse_key_fixed, num_steps),  # (n_heads, batch_size, num_steps, graph_size, embed_dim)
            self._make_heads(glimpse_val_fixed, num_steps),  # (n_heads, batch_size, num_steps, graph_size, embed_dim)
            logit_key_fixed.contiguous()  # [batch_size, 1, graph_size+1, embed_dim]
        )
        return AttentionModelFixed(embeddings, fixed_context, *fixed_attention_node_data)

    def _get_log_p_topk(self, fixed, state, k=None, normalize=True):
        log_p, _,_ = self._get_log_p(fixed, state, normalize=normalize)

        # Return topk
        if k is not None and k < log_p.size(-1):
            return log_p.topk(k, -1)

        # Return all, note different from torch.topk this does not give error if less than k elements along dim
        return (
            log_p,
            torch.arange(log_p.size(-1), device=log_p.device, dtype=torch.int64).repeat(log_p.size(0), 1)[:, None, :]
        )

    def _get_log_p(self, fixed, state, drone, deport_num, charge_station_num,drone_path_contex,normalize=True):
        # fixed: node_embeddings(embeddings), context_node_project(graph_embed), glimpse_key, glimpse_val, logits_key
        # Compute query = context node embedding, 相同维度数字相加
        # fixed.context_node_projected (graph_embedding): (batch_size, 1, embed_dim), query: [batch_size, num_drone, embed_dim]
        query = fixed.context_node_projected + drone_path_contex+\
                self.project_step_context(self._get_parallel_step_context(fixed.node_embeddings,
                                                                          state, drone))  # after project: [batch_size, 1, embed_dim] 这里是query的部分，按住上一个吐出的点和车的capacity 去询问下一个应该是哪一个点

        # Compute keys and values for the nodes
        glimpse_K, glimpse_V, logit_K = self._get_attention_node_data(fixed, state)

        # Compute the mask
        mask, non_cus_index,need_charge = state.get_mask(drone,deport_num,charge_station_num)  # [batch_size, 1, graph_size]

        # Compute logits (unnormalized log_p)  log_p:[batch_size, num_drone, graph_size], glimpse:[batch_size, num_drone, embed_dim]
        log_p, glimpse = self._one_to_many_logits(query, glimpse_K, glimpse_V, logit_K, mask, drone)

        if normalize:
            log_p = F.log_softmax(log_p / self.temp, dim=-1)

        assert not torch.isnan(log_p).any()

        return log_p, mask, non_cus_index, need_charge

    def _get_parallel_step_context(self, embeddings, state, drone, from_depot=False):
        """
        Returns the context per step, optionally for multiple steps at once (for efficient evaluation of the model)

        :param embeddings: (batch_size, graph_size, embed_dim)
        :param prev_a: (batch_size, num_steps)
        :param first_a: Only used when num_steps = 1, action of first step or None if first step
        :return: (batch_size, num_steps, context_dim)
        """

        current_node = (state.get_current_node()).clone()
        batch_size, num_drone = current_node.size()
        num_steps = 1

        if self.is_hcvrp:
            # Embedding of previous node + remaining capacity
            if from_depot:
                # 1st dimension is node idx, but we do not squeeze it since we want to insert step dimension
                # i.e. we actually want embeddings[:, 0, :][:, None, :] which is equivalent
                return embeddings[:, 0:1, :].expand(batch_size, num_drone, embeddings.size(-1)),
                        # used capacity is 0 after visiting depot

            else:
                 return torch.cat(
                     ( torch.gather(embeddings,1,current_node[torch.arange(batch_size), drone].contiguous().view(batch_size, num_steps, 1).expand(batch_size, num_steps, embeddings.size(-1))).view(batch_size, num_steps, embeddings.size(-1)),
                    state.drone_cur_time.gather(1, drone[:,None,None].expand(state.drone_cur_time.size(0),state.drone_cur_time.size(2) , 1)),
                       state.lengths[:,:,None].gather(1, drone[:, None, None].expand(state.lengths.size(0),state.drone_cur_time.size(2), 1)),
                       state.drone_remain_energy.gather(1, drone[:, None, None].expand(state.lengths.size(0),state.drone_cur_time.size(2), 1)),
                       state.drone_rema_capa.gather(1, drone[:, None, None].expand(state.lengths.size(0),state.drone_cur_time.size(2), 1))),
                     -1
                                   )








        if self.is_pdvrp:
            # Embedding of previous node + remaining capacity
            if from_depot:
                # 1st dimension is node idx, but we do not squeeze it since we want to insert step dimension
                # i.e. we actually want embeddings[:, 0, :][:, None, :] which is equivalent
                return torch.cat(  # [batch_size, num_steps, 2*embed_dim] step_contex_dim
                    (
                        embeddings[:, 0:1, :].expand(batch_size, num_steps, embeddings.size(-1)),
                        torch.gather(
                            embeddings,
                            1,
                            current_node.contiguous().view(batch_size, num_steps, 1)
                                .expand(batch_size, num_steps, embeddings.size(-1))
                        ).view(batch_size, num_steps, embeddings.size(-1))
                    ),
                    -1
                )
            else:
                return torch.gather(
                    embeddings,
                    1,
                    current_node.contiguous()
                        .view(batch_size, num_steps, 1)
                        .expand(batch_size, num_steps, embeddings.size(-1))
                ).view(batch_size, num_steps, embeddings.size(-1))

        if self.is_vrp:
            # Embedding of previous node + remaining capacity
            if from_depot:
                # 1st dimension is node idx, but we do not squeeze it since we want to insert step dimension
                # i.e. we actually want embeddings[:, 0, :][:, None, :] which is equivalent
                return torch.cat(
                    (
                        embeddings[:, 0:1, :].expand(batch_size, num_steps, embeddings.size(-1)),
                        # used capacity is 0 after visiting depot
                        self.problem.droneICLE_CAPACITY - torch.zeros_like(state.used_capacity[:, :, None])
                    ),
                    -1
                )
            else:
                return torch.cat(
                    (
                        torch.gather(
                            embeddings,  # [batch_size, graph_size, embed_dim]
                            1,
                            current_node.contiguous()
                                .view(batch_size, num_steps, 1)
                                .expand(batch_size, num_steps, embeddings.size(-1))
                        ).view(batch_size, num_steps, embeddings.size(-1)),  # [batch_size, num_steps, embed_dim]
                        self.problem.droneICLE_CAPACITY - state.used_capacity[:, :, None]
                    ),
                    -1
                )

        elif self.is_orienteering or self.is_pctsp:
            return torch.cat(
                (
                    torch.gather(
                        embeddings,
                        1,
                        current_node.contiguous()
                            .view(batch_size, num_steps, 1)
                            .expand(batch_size, num_steps, embeddings.size(-1))
                    ).view(batch_size, num_steps, embeddings.size(-1)),
                    (
                        state.get_remaining_length()[:, :, None]
                        if self.is_orienteering
                        else state.get_remaining_prize_to_collect()[:, :, None]
                    )
                ),
                -1
            )

        else:  # TSP

            if num_steps == 1:  # We need to special case if we have only 1 step, may be the first or not
                if state.i.item() == 0:
                    # First and only step, ignore prev_a (this is a placeholder)
                    return self.W_placeholder[None, None, :].expand(batch_size, 1, self.W_placeholder.size(-1))
                else:
                    return embeddings.gather(
                        1,
                        torch.cat((state.first_a, current_node), 1)[:, :, None].expand(batch_size, 2,
                                                                                       embeddings.size(-1))
                    ).view(batch_size, 1, -1)
            # More than one step, assume always starting with first
            embeddings_per_step = embeddings.gather(
                1,
                current_node[:, 1:, None].expand(batch_size, num_steps - 1, embeddings.size(-1))
            )
            return torch.cat((
                # First step placeholder, cat in dim 1 (time steps)
                self.W_placeholder[None, None, :].expand(batch_size, 1, self.W_placeholder.size(-1)),
                # Second step, concatenate embedding of first with embedding of current/previous (in dim 2, context dim)
                torch.cat((
                    embeddings_per_step[:, 0:1, :].expand(batch_size, num_steps - 1, embeddings.size(-1)),
                    embeddings_per_step
                ), 2)
            ), 1)

    def _one_to_many_logits(self, query, glimpse_K, glimpse_V, logit_K, mask, drone):
        batch_size, num_step, embed_dim = query.size()
        key_size = val_size = embed_dim // self.n_heads  # query and K both have key_size

        # Compute the glimpse, rearrange dimensions so the dimensions are (n_heads, batch_size, num_step, 1, key_size)
        glimpse_Q = query.view(batch_size, num_step, self.n_heads, 1, key_size).permute(2, 0, 1, 3, 4)

        # Batch matrix multiplication to compute compatibilities (n_heads, batch_size, num_step, 1, graph_size)
        # glimpse_K (n_heads, batch_size, 1, graph_size, key_size)
        compatibility = torch.matmul(glimpse_Q, glimpse_K.transpose(-2, -1)) / math.sqrt(glimpse_Q.size(-1))

        if self.mask_inner:  # True
            assert self.mask_logits, "Cannot mask inner without masking logits"  # True
            # mask: # [batch_size, num_drone, graph_size]
            compatibility[mask[None, :, :, None, :].expand_as(compatibility)] = -math.inf  # nask visited nodes and nodes cannot be visited

        # Batch matrix multiplication to compute heads (n_heads, batch_size, num_step, 1, val_size)
        heads = torch.matmul(F.softmax(compatibility, dim=-1), glimpse_V)

        # Project to get glimpse/updated context node embedding (batch_size, num_step, 1, embedding_dim)
        glimpse = self.project_out(
            heads.permute(1, 2, 3, 0, 4).contiguous().view(-1, num_step, 1, self.n_heads * val_size))

        # Now projecting the glimpse is not needed since this can be absorbed into project_out
        final_Q = glimpse
        # logits_K, (batch_size, 1, graph_size, embed_dim)
        # Batch matrix multiplication to compute logits (batch_size, num_step, graph_size)
        logits = torch.matmul(final_Q, logit_K.transpose(-2, -1)).squeeze(-2) / math.sqrt(final_Q.size(-1))

        # From the logits compute the probabilities by clipping, masking and softmax
        if self.tanh_clipping > 0:  # 10
            # print*(F.tanh(logits))
            logits = torch.tanh(logits) * self.tanh_clipping
        if self.mask_logits:  # True
            logits[mask] = -math.inf

        return logits, glimpse.squeeze(-2)  # glimpse[batch_size, num_drone, embed_dim]

    def _get_attention_node_data(self, fixed, state):

        return fixed.glimpse_key, fixed.glimpse_val, fixed.logit_key

    def _make_heads(self, v, num_steps=1):  # v: [batch_size, 1, graph_size+1, embed_dim]
        assert num_steps is None or v.size(1) == 1 or v.size(1) == num_steps

        return (
            v.contiguous().view(v.size(0), v.size(1), v.size(2), self.n_heads, -1)
                .expand(v.size(0), v.size(1) if num_steps is None else num_steps, v.size(2), self.n_heads, -1)
                .permute(3, 0, 1, 2, 4)  # (n_heads, batch_size, num_steps, graph_size, embed_dim)
        )

