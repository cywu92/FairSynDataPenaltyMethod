import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
from sklearn.exceptions import ConvergenceWarning
warnings.simplefilter(action='ignore', category=ConvergenceWarning)

import torch
from torch import optim
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import random
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8" # ":4096:8" ":16:8"

from mycodes.ctgan.myctgan import CTGAN, Generator, Discriminator
# from ctgan.synthesizers.ctgan import CTGANSynthesizer, Generator, Discriminator
from ctgan.data_sampler import DataSampler
from mycodes.my_data_transformer import DataTransformer
# from ctgan.data_transformer import DataTransformer
from mycodes.ctgan.rdp_accountant import compute_rdp, get_privacy_spent, compute_rdp_vectorized

def set_all_seeds(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    os.environ['PYTHONHASHSEED'] = str(seed)

# Basic differential private CTGAN Synthesizer
class DPCTGANSynthesizer(CTGAN):
    """
        Basic differential private CTGAN Synthesizer
        Algorithm: https://arxiv.org/pdf/1801.01594.pdf
    Args:
        private (bool):
            Inject random noise during optimization procedure in order to achieve
            differential privacy. Currently only naively inject noise.
            Defaults to ``False``.
        clip_coeff (float):
            Gradient clipping bound. Defaults to ``0.1``.
        sigma (int):
            Noise scale. Defaults to ``2``.
        epsilon (int):
            Differential privacy budget
        delta (float):
            Differential privacy budget

    """
    def __init__(self, 
                 # CTGAN settings
                embedding_dim=128, # default = 128
                generator_dim=(256, 256), # default = (256, 256)
                discriminator_dim=(256, 256), # default = (256, 256)
                generator_lr=2e-4, # default = 2e-4
                generator_decay=1e-6, # default = 1e-6
                discriminator_lr=2e-4, # default = 2e-4
                betas=(0.5, 0.9), # default = (0.5, 0.99); CTGAN default = (0.5, 0.9)
                discriminator_decay=1e-6, # default = 1e-6
                batch_size=500, # default = 500
                discriminator_steps=1, # default = 1
                log_frequency=False, # default = True
                verbose=False,
                epochs=300, # default = 300
                pac=10, # default = 10
                cuda=True,
                # DP settings
                clip_coeff=0.1, # default = 0.1
                sigma=1, # default = 1
                target_epsilon=3, # default = 3
                target_delta=1e-5 # default = 1e-5
            ):

        assert batch_size % 2 == 0 , f"Batch size: {batch_size}"

        super(DPCTGANSynthesizer, self).__init__(embedding_dim, generator_dim, discriminator_dim,
                         generator_lr, generator_decay, discriminator_lr, betas,
                         discriminator_decay, batch_size, discriminator_steps,
                         log_frequency, verbose, epochs, pac, cuda)

        self._clip_coeff = clip_coeff
        self._sigma = sigma
        self._target_epsilon = target_epsilon
        self._target_delta = target_delta
        self._loss_values = None

        print(f'Init CTGAN with differential privacy.  Target epsilon: {self._target_epsilon}')


    def get_config(self):
        return f"Clip Coefficient: {self._clip_coeff}\n" \
               f"Sigma: {self._sigma}\n" \
               f"Target Epsilon: {self._target_epsilon}\n" \
               f"Target delta: {self._target_delta}\n"


    def fit(self, train_data, discrete_columns=tuple()):

        self._validate_discrete_columns(train_data, discrete_columns)
        set_all_seeds()

        self._transformer = DataTransformer()
        self._transformer.fit(train_data, discrete_columns)

        train_data = self._transformer.transform(train_data)

        self._data_sampler = DataSampler(
            train_data,
            self._transformer.output_info_list,
            self._log_frequency)

        data_dim = self._transformer.output_dimensions

        self._generator = Generator(
            self._embedding_dim + self._data_sampler.dim_cond_vec(),
            self._generator_dim,
            data_dim
        ).to(self._device)

        discriminator = Discriminator(
            data_dim + self._data_sampler.dim_cond_vec(),
            self._discriminator_dim,
            pac=self.pac
        ).to(self._device)

        optimizerG = optim.Adam(
            self._generator.parameters(), lr=self._generator_lr, betas=self._betas,
            weight_decay=self._generator_decay
        )

        optimizerD = optim.Adam(
            discriminator.parameters(), lr=self._discriminator_lr,
            betas=self._betas, weight_decay=self._discriminator_decay
        )

        mean = torch.zeros(self._batch_size, self._embedding_dim, device=self._device)
        std = mean + 1

        self.loss_values = pd.DataFrame(columns=['Epoch', 'Generator Loss', 'Distriminator Loss'])

        i = 0
        self._G_losses = []
        self._D_losses = []
        self._epsilons = []
        epsilon = 0
        steps = 0
        epoch = 0
        noise_add_count = 0
        epochs_to_add_noise = 5

        steps_per_epoch = max(len(train_data) // self._batch_size, 1)

        while epsilon < self._target_epsilon:

            # decrease noise scale after 10 noise injections
            if noise_add_count < 10:
                current_sigma = self._sigma
            else:
                # current_sigma = 1
                current_sigma = max(1, self._sigma - (noise_add_count // 10) * 0.5)

            # add noise every 5 epochs
            if epoch % epochs_to_add_noise == 0:
                noise_scale = current_sigma
                noise_add_count += 1
            else:
                noise_scale = 0 
            # noise_scale = current_sigma # self._sigma

            for id_ in range(steps_per_epoch):

                ############################
                # (1) Update D network
                ###########################
                for n in range(self._discriminator_steps):
                    
                    for name, param in discriminator.named_parameters():
                        if param.grad is not None:
                            # clip gradient by the threshold C
                            clipped_gradient = param.grad / max(1, torch.norm(param.grad,
                                                                              2) / self._clip_coeff)
                            # generate random noise from a Gaussian distribution
                            # noise = torch.DoubleTensor(param.size()) \
                            #     .normal_(0, (self._sigma * self._clip_coeff) ** 2) \
                            #     .to(self._device)

                            if noise_scale > 0:
                                # noise = torch.DoubleTensor(param.size()) \
                                #     .normal_(0, (noise_scale * self._clip_coeff) ** 2) \
                                #     .to(self._device)
                                noise = torch.FloatTensor(param.size()) \
                                    .normal_(0, (noise_scale * self._clip_coeff) ** 2) \
                                    .to(self._device)
                            else:
                                noise = torch.zeros(param.size(), device=self._device)

                            param.grad = (clipped_gradient + noise).float()
                    
                    if noise_scale > 0:
                        steps += 1

                    # train with fake
                    # set_all_seeds()
                    fakez = torch.normal(mean=mean, std=std)
                    condvec = self._data_sampler.sample_condvec(self._batch_size)

                    if condvec is None:
                        c1, m1, col, opt = None, None, None, None
                        real = self._data_sampler.sample_data(train_data, self._batch_size, col, opt)
                    else:
                        c1, m1, col, opt = condvec
                        c1 = torch.from_numpy(c1).to(self._device)
                        m1 = torch.from_numpy(m1).to(self._device)
                        fakez = torch.cat([fakez, c1], dim=1)

                        # set_all_seeds()
                        # perm = np.arange(self._batch_size)
                        # np.random.shuffle(perm)
                        perm = np.random.permutation(self._batch_size)
                        real = self._data_sampler.sample_data(
                            train_data, self._batch_size, col[perm], opt[perm])
                        c2 = c1[perm]

                    fake = self._generator(fakez)
                    fakeact = self._apply_activate(fake)

                    real = torch.from_numpy(real.astype('float32')).to(self._device)

                    if c1 is not None:
                        fake_cat = torch.cat([fakeact, c1], dim=1)
                        real_cat = torch.cat([real, c2], dim=1)
                    else:
                        real_cat = real
                        fake_cat = fakeact

                    y_fake = discriminator(fake_cat)
                    y_real = discriminator(real_cat)

                    pen = discriminator.calc_gradient_penalty(
                        real_cat, fake_cat, self._device, self.pac)

                    loss_d = -(torch.mean(y_real) - torch.mean(y_fake))  # + pen

                    optimizerD.zero_grad(set_to_none=False)
                    pen.backward(retain_graph=True)
                    loss_d.backward()  # Calculate gradients for D in backward pass
                    optimizerD.step()  # Update D

                ############################
                # (2) Update G network
                ###########################
                # set_all_seeds()
                fakez = torch.normal(mean=mean, std=std)
                condvec = self._data_sampler.sample_condvec(self._batch_size)

                if condvec is None:
                    c1, m1, col, opt = None, None, None, None
                else:
                    c1, m1, col, opt = condvec
                    c1 = torch.from_numpy(c1).to(self._device)
                    m1 = torch.from_numpy(m1).to(self._device)
                    fakez = torch.cat([fakez, c1], dim=1)

                fake = self._generator(fakez)  # Generate fake data batch with G
                fakeact = self._apply_activate(fake)

                # Since we just updated D, perform another forward pass
                if c1 is not None:
                    y_fake = discriminator(torch.cat([fakeact, c1], dim=1))
                else:
                    y_fake = discriminator(fakeact)

                if condvec is None:
                    cross_entropy = 0
                else:
                    cross_entropy = self._cond_loss(fake, c1, m1)

                # Calculate G's loss based on this output
                loss_g = -torch.mean(y_fake) + cross_entropy

                optimizerG.zero_grad(set_to_none=False)
                loss_g.backward()  # Calculate gradients for G
                optimizerG.step()  # Update G

            # Save losses for plotting later
            self._G_losses.append(loss_g.item())
            self._D_losses.append(loss_d.item())
            epoch += 1

            # CY customizing
            generator_loss = loss_g.detach().cpu().item()
            discriminator_loss = loss_d.detach().cpu().item()
            epoch_loss_df = pd.DataFrame({
                'Epoch': [epoch],
                'Generator Loss': [generator_loss],
                'Discriminator Loss': [discriminator_loss],
            })
            if not self.loss_values.empty:
                self.loss_values = pd.concat([self.loss_values, epoch_loss_df]).reset_index(
                    drop=True
                )
            else:
                self.loss_values = epoch_loss_df

            # calculate current privacy cost using the accountant
            if epoch % epochs_to_add_noise == 0:
                max_lmbd = 4095
                lmbds = range(2, max_lmbd + 1)
                # original code: too slow
                # rdp_orig = compute_rdp(self._batch_size / len(train_data),
                #                   self._sigma, steps, lmbds)
                q = self._batch_size / len(train_data)
                rdp_vec = compute_rdp_vectorized(q, self._sigma, steps, lmbds)
                # print("Original RDP:", rdp_orig)
                # print("Vectorized RDP:", rdp_vec)
                # print("Difference:", np.abs(rdp_orig - rdp_vec))
                rdp = rdp_vec
                epsilon, _, _ = get_privacy_spent(lmbds, rdp, None, self._target_delta)
                self._epsilons.append(epsilon)

            # Output training stats
            if self._verbose:
                print(f"Epoch {i + 1}, "
                      f"Loss G: {loss_g.detach().cpu(): .4f}, "
                      f"Loss D: {loss_d.detach().cpu(): .4f}, "
                      f"Epsilon: {epsilon:.4f}", flush=True)
                i += 1

        # self.plot_losses()

    def plot_losses(self, save=False):
        plt.figure(figsize=(10, 5))
        plt.title("Generator and Discriminator Loss during training")
        plt.plot(self._G_losses, label='G')
        plt.plot(self._D_losses, label='D')
        plt.xlabel('iterations')
        plt.ylabel('Loss')
        intervals = len(self._G_losses) // 5 if len(self._G_losses) > 5 else len(self._G_losses)
        x_ticks = np.arange(0, len(self._G_losses), intervals)
        plt.xticks(x_ticks)
        plt.legend()
        if save:
            plt.savefig('losses.png')
        plt.show()


