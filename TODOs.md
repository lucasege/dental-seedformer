- [X] What are my encoders and decoders really doing?
    Encoder: takes in the point cloud data and "encodes" it into a latent space where we can do learning against. Right now it's doing this by getting each point's features and pool maxing to get 256 features from the points (e.g. this molar is sharp in this corner, etc.). It then passes this into the global MLP which then learns against those features into a feature_dim vector.
    Decoder: takes in this latent space described vector and outputs a point-cloud of the predicted tooth. It does this using a "folding net" which creates a static 2D grid of points and folds them in place to replicate a 3D structure (this gives better "neighborliness" and maintains a sheet that is fully connected).
- [X] What's the intuititon for activation functions?
    They introduce non-linearity, without activation functions ML models are just big matrix multiplication. By introducing activation functions you add some non-linearity to learn more relationships. Now it can learn more complex shapes like curves or non linear shapes.
- [X] What is training loss vs. validation loss and do I need both?
    These are just named for the data sets they are targeting and used for I guess debugging and evaluation. They both are just calculating loss based on my loss function for a given dataset + predictions + ground truth. The training loss is used to actually tune the model (e.g. the model internalizes the loss, calculated backprops, "learns") whereas validator loss is just reported to get a sense for how things are going and to measure how well the model is performing (and track the best model).
- [X] Why are grads zeroed in places?
    This is to zero our the learning from the last step. This is a manual process to allow more control e.g. if you wanted to learn multiple "batches" at once to basically increase your batch size without neeidng more memory to do it all at once.
- [X] What is conv1d exactly?
    A convolutional layer, basically a sliding window across points. So typically you could set your kernel size to something like 3 to see given 3 points together, multiply the weights and get a feature. However for our case of point clouds we set it to 1 so that it reviews each point on its own (basically a linear layer). This is necessary since we have unordered data. In theory if we had a larger kernel size we could be learning relationships between points, but since these are unordered we would be learning random relationships/features based on the ordering we don't control.
- [X] Can i compare a weight sharing model vs. a not weight sharing?
    Weight sharing is necessary for us with an unorderedd dataset since again we can't guarantee that point 1 is the front or the back. So if our weight was meant to express "frontness" it would be wrong as soon as the data was ordered in another way. Weight sharing allows us to try to surface features from the entire data set at once.
    This is basically just a matter of input dimensions. If you have 3 points with 2 dimensions each, you might have 6 total weights if sharing (same amount for each point). Vs. non weight sharing you might just have a ton of weights and flatten the inputs into say 6 individual points that could map to a bunch of features for each point. So if we take the inputs (say 6) and we want say 128 outputs, we now need 6 x 128 = 768 weights. It grows quickly.
- [X] How different is this from visual diffusion models like stable diffusion?
    These models are typically measured against "correct" images and try to reach that level, vs. a regression model that is just trying to minimize average loss. Specifically, the loss function for a regression task is "Minimize the distance between your guess and a target", so it can minimize this by averaging. In generative models they measure "does this look like a valid target" which is slightly different but results in the model committing to a particular path (rather than just averaging).
    In tasks like this they generally prefer the conservative model as it doesn't hallucinate shapes that wouldn't fit. It just might be slightly off, rather than being wholly different.
    The models are also fundamentally different: regression is deterministic (creates a single crown shape) vs. diffusion models that run many times to generate valid shapes.
    This regression model also compresses everything down into this bottleneck latent vector and then learns and predicts against this, losing some information. Diffusion maintains the same shape the entire time.
- [X] Review GPT conversation arround transformers + self attention
    Self attention is the "engine" or the internals of a particular layer and specifically relates to the relationship between inputs (e.g. in the context of LLMs, between tokens). This can be used for things like self attention where it is relating the tokens within the same input to each other, or cross attention where it relates between an encoder output and the current input of the decoder. Attention does this via these 3 learned vectors, Q (query, what am I looking for), K (keys, what I have to offer) and V (values, what are the values I'm offering at these keys).
    Transformers are the model / orchestration of many attention layers into blocks to then build out a model. There is a particular standard architecture of taking many self attention blocks with feed forward layers between them to build out a transformer architecture.
    Transformers also make self attention scalable and trainable by parallelizing across multiple "heads" so you can have many heads of attention that all run in parallel and then only communicate for the sharing of relationship data.
- [X] Run through Andrej's implementation of GPT
    Very useful demo, made a lot of things clear on how self attention and transformers work and also how things like pretraining vs. fine tuning work (pretraining is learning the weights for the decoder to just generate text, fine tuning is then taking this decoder network and making it work as an AI assistant). Also some useful context in the video on how to do this all efficiently (using matrix multiplication and parallelizing as much as possible across both the batch dimension and also across input dimensions).
- [X] Simplify current model(s).py and understand the entire loop (training, batching, validation, data ingestion, etc.) end to end so I can reproduce it
    Almost done -- I'd like to do this end to end by myself so I know for sure I understand it.
    Feeling good, this all feels more familiar now (load data, normalize/pre-process, run training loop (model.train, go over each batch, zero out gradients, get prediction, calculate loss, optimize, go) and validation loop (eval, same thing) and then save the best model and do something with it).
- [X] Implement basic transformer with self attention in a 3D modeling scheme
    Done! Still need to tune the loss and eventually the encoder (and cross attention), but it's good on shapes right now, but still needs better setup to actually get good outputs.
- [X] Build some model components from scratch so I can get familiar with the np / torch semantics
    Getting better here.
- [X] Check that my overfitting code is good (should I be passing in an entire batch or just a batch full of 1 sample like I believe I currently do? Am I passing in the right data? It feels wrong that my output is so bad)
    Passing in a batch of repeats is fine, that works. I had to fix the normalization part and now it's better. The model is still not really overfitting correctly -- it's in the right space but not really splitting out like I sohuld. I should try to upgrade my loss fn.
- [X] Implement better loss function (e.g. repulsion), it should be simple to understand and incorporate.
- [X] Do the other gemini suggestions (check normalization vs. values, check initial seeds are reasonable, etc.)

Dec 26:
- [ ] Read the paper before I ask/call Ryan -- lots of relevant info to understand
- [X] Check my overfit logic -- am i passing in the training set to visualize? or the training set? and same thing for training -- i should be assessing and visualizing all the same data
- [ ] Fix encoder -- loss is blowing up
    Verify dimensions are correct (e.g. conv1d runs on the right data)
    Did some fixes here
- [ ] Ask Claude to fix time blow up