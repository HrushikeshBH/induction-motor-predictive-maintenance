from scipy.io import loadmat
import numpy as np

file_path = r"D:\projects\Motor_Predictive_Maintenance\dataset\CWRU_Dataset\normal\normal_0.mat"

data = loadmat(file_path)

vibration = data['X097_DE_time']

print("Mean =", np.mean(vibration))
print("Standard Deviation =", np.std(vibration))
print("Maximum =", np.max(vibration))
print("Minimum =", np.min(vibration))
print("RMS =", np.sqrt(np.mean(vibration**2)))
