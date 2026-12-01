# Values used for the live demo deployment (eu-north-1, deployed from AWS CloudShell).
# Usage: terraform apply -var-file=demo.tfvars
# No secrets in this file: Bedrock is authorised through the ECS task's IAM role.
llm_provider = "bedrock"
llm_model    = "global.amazon.nova-2-lite-v1:0"
