import torch

def farthest_point_sample(xyz, npoint):
    """
    Input:
        xyz: pointcloud data, [B, N, 3]
        npoint: number of samples
    Return:
        centroids: sampled pointcloud index, [B, npoint]
    """
    device = xyz.device
    B, N, C = xyz.shape
    
    # Initialize centroids and distance cache
    centroids = torch.zeros(B, npoint, dtype=torch.long).to(device)
    distance = torch.ones(B, N).to(device) * 1e10
    
    # Randomly pick the first point (usually index 0 or random)
    farthest = torch.randint(0, N, (B,), dtype=torch.long).to(device)
    
    batch_indices = torch.arange(B, dtype=torch.long).to(device)
    
    for i in range(npoint):
        centroids[:, i] = farthest
        
        # Get the current farthest point's coordinates
        centroid = xyz[batch_indices, farthest, :].view(B, 1, 3)
        
        # Calculate dist from this new centroid to ALL other points
        dist = torch.sum((xyz - centroid) ** 2, -1)
        
        # Update the distance cache: 
        # For every point, is the NEW centroid closer than the closest one we've seen so far?
        mask = dist < distance
        distance[mask] = dist[mask]
        
        # Pick the point that is farthest from ALL currently selected centroids
        farthest = torch.max(distance, -1)[1]
        
    return centroids

def index_points(points, idx):
    """
    Input:
        points: input points data, [B, N, C]
        idx: sample index data, [B, S]
    Return:
        new_points:, indexed points data, [B, S, C]
    """
    device = points.device
    B = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_indices = torch.arange(B, dtype=torch.long).to(device).view(view_shape).repeat(repeat_shape)
    new_points = points[batch_indices, idx, :]
    return new_points