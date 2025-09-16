

Architecutural details:

- Seq to seq Architecture
- Input tokens and output tokens
- Input data -> Embedding module


- Final output -> Softmax (to map back to tokens)
        (Stable max, alternate to softmax)
- Categorical cross entropy 
- Sampling of the initial vectors -> z_0 from a truncated normal distribtution with std 1, truncation 2.

### Encoder details
- f_L and f_H : Encoder only Transformers with identical architecture and dimension.
- Multiple inputs, element wise addition
- LLM enhancement: RMS, Rotary Positional Encoding, Gate Linear Units & no bias term.
- Post Norm Architecture with weights initialized via truncated LeCun Normal initialization
- Scale and bias term excluded from RMSNorm


### Training details
- Adam-atan2 (scale-invariant of adam)
- Constant learning with linear warmup



### Learnings
1. Model was generating NaN values 
        Fixing the initialization with random worked
2. Model is repeating the nubmers in the final output.
        Maybe no positional encoding is added?
3. Positional Encoding is not helping, the model is finally repeating 7 only.

### Experimentations


3. Changed the loss reduction from sum to none. Since we want to punish for individual level.
Q - Where exactly none helps you and where sum helps you?
        Since we are only

4. Tried changing the layers as mentioned in the original papers and optimizer to Atan2
        The numbers are not repeating atleast (maybe increasing the depth was causing the numbers to vanish).
        Initial loss was less, then it started increasing.
        But the loss again seem to be quite static. Maybe stable softmax might do something?
        - First try with Adam optimizer only
        The numbers are not repeating, most probably the depth of the model was pushing the numbers to be repeated.

        - Try with atan2
        The repeating of numbers reduced maybe because of the depth. The numbers were pushed to one side. 
        But why increasing depth of the transformers induced repeating of the numbers.
        The loss oscillated between 1.9 to 2.2

        I saw some right prediction, it means the model is actually learning.


5. Change the softmax to stable softmax
Didn't have much impact on the data


6. Change the num classes form 10 to 9




### Gaudi Instructions
1. Use HF_HUB_DISABLE_XET=1 if the downloading doesn't start