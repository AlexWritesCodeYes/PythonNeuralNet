import math
import numpy as np

rng = np.random.default_rng()

def randomizeWeights(weightMat):
	i = len(weightMat) - 1
	j = len(weightMat[i]) - 1
	k = len(weightMat[i][j]) - 1
	weightMat = rng.random((i,j,k))

class BackProp:
	layerCount: int
	learnRate: float 
	momentum: float 
	threshold: float
	layerSize: int
	#layerSize[]: int
	previousWeight: float 
	#previousWeight[][][]: float 
	neuronOutput: float 
	#neuronOutput[][]: float 
	deltaError: float
	#deltaError[][]: float
	weight: float
	#weight[][][]: float
	data: float
	#data[][]: float
	targetData: float
	#targetData[][]: float

	#using numpy to build the matrices because it's annoying to do in raw python
	def buildWeights(self, a, b, c):
		self.previousWeight = np.zeros((a,b,c))
		self.weight = np.zeros((a,b,c))
		randomizeWeights(self.previousWeight)
		randomizeWeights(self.weight)

	def buildNeuronsAndError(self, b, c):
		self.neuronOutput = np.zeros((b,c))
		self.deltaError = np.full((b,c),0.5)

	def __init__(self, layerCount, layerSize, learnRate, momentum, threshold, data, targetData, a, b, c):
		self.layerCount = layerCount
		self.learnRate = learnRate
		self.momentum = momentum
		self.threshold = threshold
		self.layerSize = layerSize
		self.data = data
		self.targetData = targetData

		self.buildWeights(a,b,c)
		self.buildNeuronsAndError(b,c)

	def sigmoid(self, val):
		result = (1.0 / (1.0 + math.exp(0.0 - val)))
		return result

	def rootMeanSquaredError(self, inputArr, targetArr):
		square = 0.0
		for i in range(len(inputArr)):
			difference = targetArr[i] - inputArr[i]
			square = square + math.pow(difference, 2.0)
		result = math.pow((square / i), 0.5)
		return result

	def feedforward(self, inputMat, row):
		sum = 0.0
		innerLen = len(inputMat[row])

		for l in range(innerLen):
			self.neuronOutput[0][l] = inputMat[row][l]

		for i in range(1, len(self.neuronOutput)):
			for j in range(self.layerSize[i]):
				sum = 0.0
				for k in range(self.layerSize[i - 1]):
					if i < len(self.weight):
						sum += self.neuronOutput[(i - 1)][j] * self.weight[i][j][k]
				if i < len(self.weight):
					if j < len(self.weight[i]):
						sum += self.weight[i][j][(self.layerSize[(i - 1)] - 1)]
				self.neuronOutput[i][j] = self.sigmoid(sum);

	def findOutputDelta(self, target, innerLen, row): #target is a 2d matrix
		for i in range(self.layerSize[self.layerCount - 1]):
			neurOut = self.neuronOutput[i][len(self.neuronOutput[i]) - 1]
			targ = target[row][innerLen - 1]
			dErr = (targ - neurOut) * self.sigmoid(neurOut) * (1.0 - self.sigmoid(neurOut))
			self.deltaError[len(self.deltaError) - 1][i] = dErr

	def findHiddenDelta(self):
		for i in range(len(self.deltaError) - 2, 0, -1):
			for j in range(self.layerSize[i]):
				sum = 0.0
				dErr = 0.0
				for k in range(self.layerSize[i + 1]):
					sum += self.deltaError[(i + 1)][k] * self.weight[(i + 1)][k][j]
				dErr = sum * self.neuronOutput[i][j] * (1.0 - self.neuronOutput[i][j])
				self.deltaError[i][j] = dErr

	def applyMomentum(self):
		for i in range(1, self.layerCount):
			if i < len(self.weight):
				for j in range(self.layerSize[i]):
					for k in range(self.layerSize[i - 1]):
						self.weight[i][j][k] -= self.momentum * self.previousWeight[i][j][k]
					self.weight[i][j][(self.layerSize[(i - 1)] - 1)] -= self.momentum * self.previousWeight[i][j][(self.layerSize[(i - 1)] - 1)]

	def adjustWeights(self):
		for i in range(1, self.layerCount):
			if i < len(self.weight):
				for j in range(self.layerSize[i]):
					weightOld = 0.0
					for k in range(self.layerSize[i - 1]):
						self.previousWeight[i][j][k] = self.learnRate * self.deltaError[i][j] * self.neuronOutput[(i - 1)][k]
						self.weight[i][j][k] += self.previousWeight[i][j][k]
					weightOld = self.learnRate * self.deltaError[i][j]
					self.previousWeight[i][j][(self.layerSize[(i - 1)] - 1)] = weightOld
					self.weight[i][j][(self.layerSize[(i - 1)] - 1)] += weightOld

	def backPropagate(self, inputMat, target, row): #inputMat and target are both 2d matrices
		innerLen = len(target[0])

		self.feedforward(inputMat, row)

		self.findOutputDelta(target, innerLen, row)

		self.findHiddenDelta()

		self.applyMomentum()

		self.adjustWeights()

def column(matrix, index):
	return [row[index] for row in matrix]

#driver code
if __name__ == "__main__":
	layerCount = 5
	layerSize = [3,3,3,3,1]
	mse = 1.0

	momentum = 0.001 #alpha
	learnRate = 0.01 #beta
	threshold = 0.0001 
	iterations = 30000

	data = []
	trainingData = []
	targetData = []
	data = np.array([[0,0,0,0],
    [0,0,1,1],
    [0,1,0,1],
    [0,1,1,0],
    [1,0,0,1],
    [1,0,1,0],
    [1,1,0,0],
    [1,1,1,1]],dtype = np.float32)

	trainingData = np.array([[0, 0, 0],
	[0, 0, 1],
	[0, 1, 0],
	[0, 1, 1],
	[1, 0, 0],
	[1, 0, 1],
	[1, 1, 0],
	[1, 1, 1]],dtype = np.float32)

	targetData = np.array([[0,0,0,2],
    [0,0,1,2],
    [0,1,0,2],
    [0,1,1,2],
    [1,0,0,2],
    [1,0,1,2],
    [1,1,0,2],
    [1,1,1,2]],dtype = np.float32)

	bp = BackProp(layerCount, layerSize, learnRate, momentum, threshold, data, targetData, 3, 3, 4)

	rmseCount = 0
	oldRmse = 0
	rmse = 0
	killLoop = 0
	for i in range(len(data)):
		for j in range(iterations):
			#if(j % 100 == 0):
				#print("current iteration: " + str(j))

			if(killLoop == 1):
				print("iteration " + str(j))
				break

			outVal = bp.neuronOutput[len(bp.neuronOutput) - 1][0]
			bp.targetData[i][len(targetData[i]) - 1] = outVal

			bp.backPropagate(bp.targetData, bp.data, i)
			index = len(bp.targetData[0]) - 1
			rmse = bp.rootMeanSquaredError(column(bp.targetData, index), column(bp.data, index))
			
			if(oldRmse == rmse and rmse > 0.1):
				rmseCount += 1
				if(rmseCount >= 50):
					randomizeWeights(bp.weight)
					rmseCount = 0
			oldRmse = rmse

			if(rmse < threshold):
				print("training done!")
				killLoop = 1
				break
			if(np.isnan(rmse)):
				print("something has gone wrong!")
				killLoop = 1
				break
		if(rmse < threshold):
			print("training done!")
			killLoop = 1
			break

	print("test it")
	for k in range(len(trainingData)):
		bp.feedforward(trainingData, k)
	for k in range(len(bp.targetData)):
		print(bp.targetData[k])
		print()