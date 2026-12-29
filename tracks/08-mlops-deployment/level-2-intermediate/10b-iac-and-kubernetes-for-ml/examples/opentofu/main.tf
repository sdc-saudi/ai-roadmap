terraform {
  required_version = ">= 1.8.0"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.80"
    }
  }
}

provider "aws" {
  region = var.region
}

# 1. Encrypted, Versioned, Private ML Artifact Storage Bucket
resource "aws_s3_bucket" "ml_artifacts" {
  bucket = var.artifact_bucket_name

  tags = {
    Environment = var.environment
    Workload    = "ml-model-artifacts"
    ManagedBy   = "opentofu"
  }
}

resource "aws_s3_bucket_versioning" "ml_artifacts" {
  bucket = aws_s3_bucket.ml_artifacts.id

  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "ml_artifacts" {
  bucket = aws_s3_bucket.ml_artifacts.id

  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm     = "aws:kms"
      kms_master_key_id = var.kms_key_arn
    }
    bucket_key_enabled = true
  }
}

resource "aws_s3_bucket_public_access_block" "ml_artifacts" {
  bucket                  = aws_s3_bucket.ml_artifacts.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

# 2. Keyless OIDC Workload Identity Role (Least Privilege — No Static Access Keys)
resource "aws_iam_role" "ml_oidc_deployer" {
  name = "sdc-mlops-oidc-deployer-${var.environment}"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect = "Allow"
        Principal = {
          Federated = var.oidc_provider_arn
        }
        Action = "sts:AssumeRoleWithWebIdentity"
        Condition = {
          StringEquals = {
            "token.actions.githubusercontent.com:aud" = "sts.amazonaws.com"
          }
          StringLike = {
            "token.actions.githubusercontent.com:sub" = var.github_repo_sub
          }
        }
      }
    ]
  })
}

resource "aws_iam_role_policy" "ml_artifact_rw" {
  name = "ml-artifact-scoped-access"
  role = aws_iam_role.ml_oidc_deployer.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect = "Allow"
        Action = [
          "s3:GetObject",
          "s3:PutObject",
          "s3:ListBucket"
        ]
        Resource = [
          aws_s3_bucket.ml_artifacts.arn,
          "${aws_s3_bucket.ml_artifacts.arn}/models/*"
        ]
      }
    ]
  })
}

# 3. Dedicated GPU Node Pool with Taint & Accelerator Labels
resource "aws_eks_node_group" "ml_gpu_pool" {
  cluster_name    = var.eks_cluster_name
  node_group_name = "ml-gpu-inference-${var.environment}"
  node_role_arn   = aws_iam_role.ml_oidc_deployer.arn
  subnet_ids      = ["subnet-01a2b3c4d5e6f7001", "subnet-01a2b3c4d5e6f7002"]
  instance_types  = [var.gpu_instance_type]
  capacity_type   = "ON_DEMAND"

  scaling_config {
    min_size     = var.gpu_min_nodes
    desired_size = var.gpu_desired_nodes
    max_size     = var.gpu_max_nodes
  }

  labels = {
    accelerator    = "nvidia-l4"
    workload-class = "ml-gpu"
  }

  taint {
    key    = "nvidia.com/gpu"
    value  = "true"
    effect = "NO_SCHEDULE"
  }
}
