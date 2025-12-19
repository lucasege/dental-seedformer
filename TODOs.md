- [X] What are my encoders and decoders really doing?
    Encoder: takes in the point cloud data and "encodes" it into a latent space where we can do learning against. Right now it's doing this by getting each point's features and pool maxing to get 256 features from the points (e.g. this molar is sharp in this corner, etc.). It then passes this into the global MLP which then learns against those features into a feature_dim vector.
    Decoder: takes in this latent space described vector and outputs a point-cloud of the predicted tooth. It does this using a "folding net" which creates a static 2D grid of points and folds them in place to replicate a 3D structure (this gives better "neighborliness" and maintains a sheet that is fully connected).
- [X] What's the intuititon for activation functions?
    ?? Common activation functions seem to introduce extra dimensionality. The intuition I saw was basically that adding ReLU allows for a 1D layer to now express 2D (because it folds the points). So it seems like activation functions are meant to add greater expressivity, which is intuitive in the geometric case. For other cases like language I could imagine that it is basically expressing more dimensionality in the understanding of the language space, which can allow to express more complex relationships (e.g. grammar structure, syntax, etc)?
- [X] What is training loss vs. validation loss and do I need both?
    These are just named for the data sets they are targeting and used for I guess debugging and evaluation. They both are just calculating loss based on my loss function for a given dataset + predictions + ground truth. The training loss is used to actually tune the model (e.g. the model internalizes the loss, calculated backprops, "learns") whereas validator loss is just reported to get a sense for how things are going and to measure how well the model is performing (and track the best model).
- [X] Why are grads zeroed in places?
    ? This is a mechanical step in between training runs (between batches and between epochs) to basically clear out the previously calculated gradients so we can calculate them again. Basically freeing the memory?
- [ ] Can i compare a weight sharing model vs. a not weight sharing?
- [ ] How different is this from visual diffusion models like stable diffusion?
- [ ] Implement basic transformer with self attention in a 3D modeling scheme
- [ ] Build some model components from scratch so I can get familiar with the np / torch semantics
- [ ] Simplify current model(s).py and understand the entire loop (training, batching, validation, data ingestion, etc.) end to end so I can reproduce it
    Almost done -- I'd like to do this end to end by myself so I know for sure I understand it.
- [ ] Review GPT conversation arround transformers + self attention
- [ ] What is conv1d exactly?
- [ ] Run through ilya's implementation of GPT