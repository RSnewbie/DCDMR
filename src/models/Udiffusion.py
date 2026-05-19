import os
import numpy as np
import pandas as pd
import math
import random
import argparse
import torch
from torch import nn
import torch.nn.functional as F
import torch.optim.lr_scheduler as lr_scheduler


import time as Time
import ipdb


torch.pi = math.pi


def extract(a, t, x_shape):
    batch_size = t.shape[0]
    out = a.gather(-1, t.cpu())
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1))).to(t.device)

def linear_beta_schedule(timesteps, beta_start, beta_end):
    beta_start = beta_start
    beta_end = beta_end
    return torch.linspace(beta_start, beta_end, timesteps)

def cosine_beta_schedule(timesteps, s=0.008):
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0.0001, 0.9999)

def exp_beta_schedule(timesteps, beta_min=0.1, beta_max=10):
    x = torch.linspace(1, 2 * timesteps + 1, timesteps)
    betas = 1 - torch.exp(- beta_min / timesteps - x * 0.5 * (beta_max - beta_min) / (timesteps * timesteps))
    return betas

def betas_for_alpha_bar(num_diffusion_timesteps, alpha_bar, max_beta=0.999):
    """
    Create a beta schedule that discretizes the given alpha_t_bar function,
    which defines the cumulative product of (1-beta) over time from t = [0,1].
    :param num_diffusion_timesteps: the number of betas to produce.
    :param alpha_bar: a lambda that takes an argument t from 0 to 1 and
                      produces the cumulative product of (1-beta) up to that
                      part of the diffusion process.
    :param max_beta: the maximum beta to use; use values lower than 1 to
                     prevent singularities.
    """
    betas = []
    for i in range(num_diffusion_timesteps):
        t1 = i / num_diffusion_timesteps
        t2 = (i + 1) / num_diffusion_timesteps
        betas.append(min(1 - alpha_bar(t2) / alpha_bar(t1), max_beta))
    return np.array(betas)

class Udiffusion():
    def __init__(self, config):
        self.config = config
        self.timesteps = config['timesteps']
        self.beta_start = config['beta_start']
        self.beta_end = config['beta_end']
        # self.w = w

        if config['beta_sche'] == 'linear':
            self.betas = linear_beta_schedule(timesteps=self.timesteps, beta_start=self.beta_start,
                                              beta_end=self.beta_end)
        elif config['beta_sche'] == 'exp':
            self.betas = exp_beta_schedule(timesteps=self.timesteps)
        elif config['beta_sche'] == 'cosine':
            self.betas = cosine_beta_schedule(timesteps=self.timesteps)
        elif config['beta_sche'] == 'sqrt':
            self.betas = torch.tensor(betas_for_alpha_bar(self.timesteps, lambda t: 1 - np.sqrt(t + 0.0001), )).float()

        # define alphas
        self.alphas = 1. - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, axis=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)

        # calculations for diffusion q(x_t | x_{t-1}) and others
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - self.alphas_cumprod)

        self.sqrt_recip_alphas_cumprod = torch.sqrt(1. / self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = torch.sqrt(1. / self.alphas_cumprod - 1)

        self.posterior_mean_coef1 = self.betas * torch.sqrt(self.alphas_cumprod_prev) / (1. - self.alphas_cumprod)
        self.posterior_mean_coef2 = (1. - self.alphas_cumprod_prev) * torch.sqrt(self.alphas) / (
                    1. - self.alphas_cumprod)

        # calculations for posterior q(x_{t-1} | x_t, x_0)
        self.posterior_variance = self.betas * (1. - self.alphas_cumprod_prev) / (1. - self.alphas_cumprod)

    def q_sample(self, x_start, t, noise=None):
        # print(self.betas)

        if noise is None:
            noise = torch.randn_like(x_start)
            # noise = torch.randn_like(x_start) / 100

        sqrt_alphas_cumprod_t = extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(
            self.sqrt_one_minus_alphas_cumprod, t, x_start.shape
        )

        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise

    def cal_infonce_loss(self, embeds1, embeds2, all_embeds2, temp=1.0):
        normed_embeds1 = embeds1 / torch.sqrt(1e-8 + embeds1.square().sum(-1, keepdim=True))
        normed_embeds2 = embeds2 / torch.sqrt(1e-8 + embeds2.square().sum(-1, keepdim=True))
        normed_all_embeds2 = all_embeds2 / torch.sqrt(1e-8 + all_embeds2.square().sum(-1, keepdim=True))
        nume_term = -(normed_embeds1 * normed_embeds2 / temp).sum(-1)
        deno_term = torch.log(torch.sum(torch.exp(normed_embeds1 @ normed_all_embeds2.T / temp), dim=-1))
        cl_loss = (nume_term + deno_term).sum()
        return cl_loss

    def _pick_embeds(self, user_embeds, item_embeds, batch_data):
        ancs = batch_data[0]
        poss = batch_data[1]
        negs = batch_data[2]
        anc_embeds = user_embeds[ancs]
        pos_embeds = item_embeds[poss]
        neg_embeds = item_embeds[negs]
        return anc_embeds, pos_embeds, neg_embeds

    def p_losses(self, denoise_model, x_start, t_start, t, noise=None, loss_type="l2"):
        #
#         ipdb.set_trace()
        if noise is None:
            noise_x = torch.randn_like(x_start)
#             noise_t = torch.randn_like(t_start)
#             noise_v = torch.randn_like(v_start)
            # noise = torch.randn_like(x_start) / 100
# 
        #
#         ipdb.set_trace()
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise_x)  ##id
#         t_noisy = self.q_sample(x_start=t_start, t=t, noise=noise_t)  ##text
#         v_noisy = self.q_sample(x_start=v_start, t=t, noise=noise_v)  ##vision
#         ipdb.set_trace()
        predicted_x = denoise_model(x_noisy, t_start, t)
#         ipdb.set_trace()
        #
        if loss_type == 'l1':
            loss = F.l1_loss(x_start, predicted_x)
        elif loss_type == 'l2':
            loss_x = F.mse_loss(x_start, predicted_x)
#             loss_t = F.mse_loss(t_start, predicted_t)
#             loss_v = F.mse_loss(v_start, predicted_v)
            loss = loss_x 
        elif loss_type == "huber":
            loss = F.smooth_l1_loss(x_start, predicted_x)
        elif loss_type == 'cl':
            self.kd_temperature = 0.3
            ancprf_embeds, posprf_embeds, negprf_embeds = self._pick_embeds(x_start, predicted_x, batch)
            loss = self.cal_infonce_loss(ancprf_embeds, posprf_embeds, negprf_embeds, self.kd_temperature) 
            # loss = kd_loss / ancprf_embeds.shape[0]
        else:
            raise NotImplementedError()

        return loss, predicted_x


    def predict_noise_from_start(self, x_t, t, x0):
        return (
                (extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t - x0) / \
                extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape)
        )

    @torch.no_grad()
    def p_sample(self, denoise_model, x_t, t_t, t, t_index):
#         ipdb.set_trace()
        t = t.cuda()
        x_start = denoise_model(x_t, t_t, t)

        model_mean_x = (
                extract(self.posterior_mean_coef1, t, x_t.shape) * x_start +
                extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )


        if t_index == 0:
            return model_mean_x
        else:
#             ipdb.set_trace()
            posterior_variance_t_x = extract(self.posterior_variance, t, x_t.shape)
            noise_x = torch.randn_like(x_t)

            return model_mean_x + torch.sqrt(posterior_variance_t_x) * noise_x

    @torch.no_grad()
    def sample(self, denoise_model, x_start, t_start):
#         ipdb.set_trace()
       
        noise_x = torch.randn_like(x_start)
#             noise_t = torch.randn_like(t_start)
#             noise_v = torch.randn_like(v_start)
            # noise = torch.randn_like(x_start) / 100
# 
        #
#         ipdb.set_trace()
        t = torch.tensor([self.timesteps-1] * x_start.shape[0]).to(x_start.device)
#         x_t = self.q_sample(x_start, t)
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise_x)
        x_t = x_noisy
        t_t = t_start
        for n in reversed(range(0, self.timesteps)):
            x_t = self.p_sample(denoise_model, x_t, t_t,
                              torch.full((x_t.shape[0],), n, dtype=torch.long), n)
#         ipdb.set_trace()
        return x_t