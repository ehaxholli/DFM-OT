#Preparations

change the ./configs/config.yaml by adding

load_dir: the location of the trained model.

in addition change line  23 in file train.py to work_dir = 'the location of your trained model'

finally in the hydra subfolder of the folder containing the trained model, change the length in the config of the run
#Run

python train.py



