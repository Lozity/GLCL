import torch
import torch.nn as nn


class GatedGNN(nn.Module):
    def __init__(self, inputDim, timeStep, inMatrix, outMatrix):
        super(GatedGNN, self).__init__()

        self.inputDim, self.timeStep, self.inMatrix, self.outMatrix = (
            inputDim,
            timeStep,
            inMatrix,
            outMatrix,
        )

        self.fc_1_w, self.fc_1_u = (
            nn.Linear(2 * inputDim, inputDim),
            nn.Linear(inputDim, inputDim),
        )
        self.fc_2_w, self.fc_2_u = (
            nn.Linear(2 * inputDim, inputDim),
            nn.Linear(inputDim, inputDim),
        )
        self.fc_3_w, self.fc_3_u = (
            nn.Linear(2 * inputDim, inputDim),
            nn.Linear(inputDim, inputDim),
        )

    def forward(self, input):
        """
        Shape of input : (BatchSize, classNum, inputDim)
        Shape of adjMatrix : (classNum, BatchSize, BatchSize)
        """

        batchSize, nodeNum = input.size()[0], self.inMatrix.size()[0]

        allNodes = input
        inMatrix = self.inMatrix.repeat(batchSize, 1).view(batchSize, nodeNum, -1)
        outMatrix = self.outMatrix.repeat(batchSize, 1).view(batchSize, nodeNum, -1)

        for time in range(self.timeStep):
            a_c = torch.cat(
                (torch.bmm(inMatrix, allNodes), torch.bmm(outMatrix, allNodes)), 2
            )
            a_c = a_c.contiguous().view(batchSize * nodeNum, -1)

            flatten_allNodes = allNodes.view(batchSize * nodeNum, -1)

            z_c = torch.sigmoid(self.fc_1_w(a_c) + self.fc_1_u(flatten_allNodes))

            r_c = torch.sigmoid(self.fc_2_w(a_c) + self.fc_2_u(flatten_allNodes))

            h_c = torch.tanh(self.fc_3_w(a_c) + self.fc_3_u(r_c * flatten_allNodes))

            flatten_allNodes = (1 - z_c) * flatten_allNodes + z_c * h_c

            allNodes = flatten_allNodes.view(batchSize, nodeNum, -1)

        return allNodes
