import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl

# ecgnas train --label-type multi-class --sample --normalize --num-folds 8 --device cuda --leads 3 --leads 6 --model-params '{"conv1_in": 2, "conv1_out": 32, "conv1_ks
# ": 6, "conv1_padding": 2}' --loss-function focal_loss --learning-rate 0.001

class Simple1DCNN(nn.Module):
    # 1 Lead: Lead 2, 3 Leads: find best leads (likely 1, 3, 12)
    def __init__(
        self, conv1_in=32, conv1_out=32, conv1_ks=5, conv1_padding=2, num_outputs=5, input_length = 1000
    ):
        super(Simple1DCNN, self).__init__()
        self.conv1_in = conv1_in
        self.conv1_out = conv1_out
        self.conv1_ks = conv1_ks
        self.pd = conv1_padding
        self.num_outputs = num_outputs
        self.input_length = input_length

        self.conv1 = nn.Conv1d(
            in_channels=self.conv1_in,
            out_channels=self.conv1_out,
            kernel_size=self.conv1_ks,
            padding=self.pd,
        )
        # self.pool = nn.MaxPool1d(kernel_size=2, stride=2, padding=0)
        # self.fc1 = nn.Linear(self.conv1_out * 499, self.num_outputs)
        # Define the pooling layer (max pool halves the sequence length)
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2, padding=0)
        
        # Compute the output length after conv1
        # Formula: L_out = (L_in + 2*padding - kernel_size) // stride + 1.
        # Here stride is 1.
        conv_output_length = (self.input_length + 2 * self.pd - self.conv1_ks) // 1 + 1
        
        # Compute the pooled length:
        pooled_output_length = conv_output_length // 2  # Using kernel=2 and stride=2
        
        # Set up the fully-connected layer using computed flattened size
        self.fc1 = nn.Linear(self.conv1_out * pooled_output_length, self.num_outputs)


    def forward(self, x):
        if x.dim() ==1:
            x = x.unsqueeze(0).unsqueeze(0)  # N => N,1
        elif x.dim() ==2:  
            x = x.unsqueeze(0)
        x = self.pool(torch.relu(self.conv1(x)))
        x = x.view(x.size(0), -1)  # Flatten the tensor
        x = self.fc1(x)
        return x
    


class LitSimple1DCNN(pl.LightningModule):
    def __init__(self, learning_rate=0.001, **kwargs):
        """
        Initialize the LightningModule.

        Args:
            learning_rate: Learning rate for the optimizer.
            **kwargs: All other keyword arguments for the underlying network.
        """
        super(LitSimple1DCNN, self).__init__()
        # Save hyperparameters for easy access in checkpoints or logging.
        self.save_hyperparameters()
        self.model = Simple1DCNN(**kwargs)
        # You can define a loss function here
        self.loss_fn = nn.CrossEntropyLoss()

    def forward(self, x):
        # Lightning uses this for inference
        return self.model(x)

    def training_step(self, batch, batch_idx):
        # Assume batch is a tuple of (inputs, targets)
        inputs, targets = batch
        outputs = self.model(inputs)
        loss = self.loss_fn(outputs, targets)
        # Log the training loss with Lightning's built-in logger
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        inputs, targets = batch
        outputs = self.model(inputs)
        loss = self.loss_fn(outputs, targets)
        # Calculate additional metrics if needed, such as accuracy.
        preds = torch.argmax(outputs, dim=1)
        acc = (preds == targets).float().mean()
        self.log("val_loss", loss, on_epoch=True, prog_bar=True)
        self.log("val_acc", acc, on_epoch=True, prog_bar=True)
        return {"val_loss": loss, "val_acc": acc}

    def test_step(self, batch, batch_idx):
        inputs, targets = batch
        outputs = self.model(inputs)
        loss = self.loss_fn(outputs, targets)
        preds = torch.argmax(outputs, dim=1)
        acc = (preds == targets).float().mean()
        self.log("test_loss", loss, on_epoch=True)
        self.log("test_acc", acc, on_epoch=True)
        return {"test_loss": loss, "test_acc": acc}

    def configure_optimizers(self):
        # Configure your optimizer(s) and (optionally) scheduler(s)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.hparams.learning_rate)
        return optimizer