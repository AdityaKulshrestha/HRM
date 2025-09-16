import torch
import torch.nn as nn
from adam_atan2_pytorch import AdamAtan2
from model.main import HRM, HRMConfig
from dataset import load_data, SudoKuDataset
from model.utils import mask_index, total_parameters
from loguru import logger
import habana_frameworks.torch.core as htcore


def train():
    device = torch.device("hpu")
    config = HRMConfig
    
    train_dataloder, validation_dataloader = load_data("sudoku", batch_size=config.batch)
    
    
    model = HRM(config).to(device)
    model = torch.compile(model,backend="hpu_backend")

    logger.info(f"Model Parameters: {total_parameters(model) // 10e6} M")

    loss_func = torch.nn.CrossEntropyLoss(reduction="mean", ignore_index=-100)
    # optimizer = torch.optim.AdamW(model.parameters(), lr=7e-5)
    optimizer = AdamAtan2(model.parameters(), lr=1e-4)

    total_samples = 0


    for epoch in range(config.epochs):
        model.train()
        for iter, (inputs, target) in enumerate(train_dataloder):
            z_L, z_H = model.initialize_hidden_vectors()
            z_L, z_H = z_L.to(device), z_H.to(device)

            total_samples += inputs.shape[0]
            
            for step in range(config.n_supervision):
                z, logits = model(z_L, z_H, inputs.to(device))
                masked_target = mask_index(inputs, target)

                z_L, z_H = z[0].detach(), z[1].detach()      # z doesn't contributed to the gradient. Only final layer does
                # Output head -> Final state of H module -> Final state of the L module -> input embedding

                # Reshaping for loss
                logits = logits.view(-1, logits.shape[-1])            
                masked_target = masked_target.to(torch.long).view(-1).to(torch.device('hpu'))

                # logger.info(f"Logits shape: {logits.shape} Masked Target shape: {masked_target.shape}")
                
                # print(logits)
                loss = loss_func(logits, masked_target)

                loss.backward()

                optimizer.step()
                optimizer.zero_grad()
            
            # print("----------------")
            # print(masked_target)
            # print("----------------")
            # print(torch.argmax(logits, dim=1)) 
            # print("----------------")
        logger.info(f"Total Steps: {total_samples}, Total Loss: {loss}")

        if epoch != 0 and epoch % 5 ==0: 
            model.eval()
            exact_accuracy = 0
            for i, (inputs, targets) in enumerate(validation_dataloader):
                inputs = inputs.to('hpu')
                z, logits = model(z_L, z_H, inputs)
                targets = target.to("hpu")
                predictions = torch.argmax(logits, dim=-1)
                mask = inputs == 0

                exact_accuracy += (mask & (predictions == targets)).sum() / mask.sum()     # Sum only counts for True values

            logger.info(f"Average accuracy: {exact_accuracy / len(validation_dataloader)}")
            
if __name__ == "__main__":
    train()