# import pyvisa as pv
# import numpy as np
# import matplotlib as plt
# import scipy as sp
# import pandas as pd

import time
import redpitaya_scpi as scpi # file to communicate via scpi

RP_IP = '169.254.96.145' # Red Pitaya's IP address
RP_PORT = 5000 # Red Pitaya's port

rp_s = scpi.scpi(RP_IP) 

for i in range(0,10,1):
	rp_s.tx_txt('DIG:PIN LED0,1')
	time.sleep(1)
	rp_s.tx_txt('DIG:PIN LED,0')
	time.sleep(1)

rp_s.close()