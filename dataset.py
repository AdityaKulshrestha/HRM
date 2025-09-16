import torch
from datasets import load_dataset
from torch.utils.data import Dataset, DataLoader
import habana_frameworks.torch.core as htcore


def load_data(name: str = "sudoku", samples: int = 15000, batch_size: int = 256):
    ds = load_dataset("Ritvik19/Sudoku-Dataset")
    if name == "sudoku":
        train_samples = ds["train"].select(range(samples))
        validation_samples = ds["validation"].select(range(samples))

    train_dataset = SudoKuDataset(train_samples)
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
    )

    validation_dataset = SudoKuDataset(validation_samples)
    validation_dataloader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=True,
    )
    return train_dataloader, validation_dataloader


class SudoKuDataset(Dataset):
    def __init__(self, puzzles):

        self.puzzles = puzzles
    
    def __len__(self):
        return len(self.puzzles)
    
    def __getitem__(self, idx):
        # Fetches the features
        puzzle_nums = [int(chr) for chr in self.puzzles[idx]["puzzle"]]
        solution_nums = [int(chr) for chr in self.puzzles[idx]["solution"]]
        puzzle = torch.tensor(puzzle_nums, dtype=torch.long)
        solution = torch.tensor(solution_nums, dtype=torch.long)
        return puzzle, solution

    