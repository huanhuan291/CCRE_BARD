# Instruction

CCRE-BARD has four configurations: the baseline (`ccre_bard.yaml`) and three variants (`ccre_bard_a.yaml`, `ccre_bard_b.yaml`, `ccre_bard_c.yaml`). They differ only in the number of EFL layers (notation in config files is `fft_nums`).

The CSRM block contains **no** EFL layers and **3** CSR Mamba layers, and CSRM-F block consists of **2** EFL layers and **a** subsequent CSR Mamba layer.
