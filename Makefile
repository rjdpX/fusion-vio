.PHONY: env smoke-data train-vision train-imu train-fusion eval-vision eval-imu eval-fusion

env:
	conda env create -f environment.yml

smoke-data:
	blender --background --python scripts/blender_generate.py -- --output data/smoke --textures data/textures --splits train:2,val:1,test:1 --duration 0.5 --rate 50 --camera-stride 5 --resolution 128 --samples 8

train-vision:
	python -m deepvio.train --config configs/vision.yaml

train-imu:
	python -m deepvio.train --config configs/imu.yaml

train-fusion:
	python -m deepvio.train --config configs/fusion.yaml

eval-vision:
	python -m deepvio.evaluate --config configs/vision.yaml --checkpoint outputs/vision/best.pt --split test

eval-imu:
	python -m deepvio.evaluate --config configs/imu.yaml --checkpoint outputs/imu/best.pt --split test

eval-fusion:
	python -m deepvio.evaluate --config configs/fusion.yaml --checkpoint outputs/fusion/best.pt --split test
