- [X] What are my encoders and decoders really doing?
    Encoder: takes in the point cloud data and "encodes" it into a latent space where we can do learning against. Right now it's doing this by getting each point's features and pool maxing to get 256 features from the points (e.g. this molar is sharp in this corner, etc.). It then passes this into the global MLP which then learns against those features into a feature_dim vector.
    Decoder: takes in this latent space described vector and outputs a point-cloud of the predicted tooth. It does this using a "folding net" which creates a static 2D grid of points and folds them in place to replicate a 3D structure (this gives better "neighborliness" and maintains a sheet that is fully connected).
- [ ] Run through ilya's implementation of GPT
- [ ] What is training loss vs. validation loss and do I need both?
- [ ] Why are grads zeroed in places?
- [ ] What's the intuititon for activation functions?
- [ ] Implement a better "grid based" decoder
    - How do I know its the decoder and not the encoder? because of the location being right? but couldn't the encoder be fucking up how its describing the geometry?
- [ ] Can i compare a weight sharing model vs. a not weight sharing?
- [ ] How different is this from visual diffusion models like stable diffusion?
- [ ] Implement basic transformer with self attention in a 3D modeling scheme
- [ ] Build some model components from scratch so I can get familiar with the np / torch semantics
- [ ] Simplify current model(s).py and understand the entire loop (training, batching, validation, data ingestion, etc.) end to end so I can reproduce it
- [ ] Review GPT conversation arround transformers + self attention
- [ ] What is conv1d exactly?