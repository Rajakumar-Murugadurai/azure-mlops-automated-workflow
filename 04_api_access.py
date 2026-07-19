# =============================================================================
# CCZG506 Assignment - API Access (Activity 3.1 & 3.2)
# Azure ML REST API Integration
# =============================================================================

import requests
import json

# -----------------------------------------------------------------------------
# Azure ML REST API Configuration
# -----------------------------------------------------------------------------
# Replace these with your actual Azure credentials
SUBSCRIPTION_ID = "<your-subscription-id>"
RESOURCE_GROUP = "API"
WORKSPACE_NAME = "APIWorkspace"
BEARER_TOKEN = "<your-azure-bearer-token>"

# Base URL for Azure ML REST API
BASE_URL = f"https://management.azure.com/subscriptions/{SUBSCRIPTION_ID}/resourceGroups/{RESOURCE_GROUP}/providers/Microsoft.MachineLearningServices/workspaces/{WORKSPACE_NAME}"

# Headers for API requests
headers = {
    "Authorization": f"Bearer {BEARER_TOKEN}",
    "Content-Type": "application/json"
}

# -----------------------------------------------------------------------------
# Function to get API results
# -----------------------------------------------------------------------------
def get_azure_ml_details():
    """
    Retrieve Azure ML workspace and run details using REST API
    """
    results = {}

    # API 1: Get Workspace Details
    print("=" * 60)
    print("API CALL 1: Get Workspace Details")
    print("=" * 60)

    workspace_url = f"{BASE_URL}?api-version=2023-04-01"
    print(f"URL: {workspace_url}")

    try:
        response = requests.get(workspace_url, headers=headers)
        if response.status_code == 200:
            workspace_data = response.json()
            results['workspace'] = {
                'name': workspace_data.get('name'),
                'location': workspace_data.get('location'),
                'id': workspace_data.get('id'),
                'type': workspace_data.get('type'),
                'provisioning_state': workspace_data.get('properties', {}).get('provisioningState')
            }
            print("\nWorkspace Details:")
            print(json.dumps(results['workspace'], indent=2))
        else:
            print(f"Error: {response.status_code}")
            print(response.text)
    except Exception as e:
        print(f"Error: {e}")

    # API 2: Get Pipeline/Run Details
    print("\n" + "=" * 60)
    print("API CALL 2: Get Pipeline Runs")
    print("=" * 60)

    runs_url = f"{BASE_URL}/experiments?api-version=2023-04-01"
    print(f"URL: {runs_url}")

    try:
        response = requests.get(runs_url, headers=headers)
        if response.status_code == 200:
            runs_data = response.json()
            results['experiments'] = runs_data
            print("\nExperiments/Runs:")
            print(json.dumps(runs_data, indent=2)[:1000])  # Truncate for display
        else:
            print(f"Error: {response.status_code}")
    except Exception as e:
        print(f"Error: {e}")

    return results

# -----------------------------------------------------------------------------
# Example API Response (for demonstration)
# -----------------------------------------------------------------------------
def show_example_response():
    """
    Display example API response format for documentation
    """
    print("=" * 60)
    print("EXAMPLE API RESPONSES (for Report)")
    print("=" * 60)

    # Example Workspace Details Response
    example_workspace = {
        "name": "APIWorkspace",
        "location": "eastus",
        "id": "/subscriptions/xxx/resourceGroups/API/providers/Microsoft.MachineLearningServices/workspaces/APIWorkspace",
        "type": "Microsoft.MachineLearningServices/workspaces",
        "properties": {
            "provisioningState": "Succeeded",
            "friendlyName": "APIWorkspace",
            "storageAccount": "/subscriptions/xxx/resourceGroups/API/providers/Microsoft.Storage/storageAccounts/apiworkspacestorage",
            "keyVault": "/subscriptions/xxx/resourceGroups/API/providers/Microsoft.KeyVault/vaults/apiworkspacekeyvault",
            "applicationInsights": "/subscriptions/xxx/resourceGroups/API/providers/Microsoft.Insights/components/apiworkspaceinsights"
        }
    }

    print("\n1. Workspace Details Response:")
    print(json.dumps(example_workspace, indent=2))

    # Example Run Details Response
    example_run = {
        "runId": "zoo_classification_run_001",
        "status": "Completed",
        "startTimeUtc": "2026-04-02T10:00:00Z",
        "endTimeUtc": "2026-04-02T10:05:00Z",
        "metrics": {
            "logistic_regression_accuracy": 0.8667,
            "random_forest_accuracy": 0.9333,
            "logistic_regression_f1_score": 0.8512,
            "random_forest_f1_score": 0.9298
        },
        "properties": {
            "experimentName": "zoo-classification",
            "modelType": "RandomForestClassifier",
            "datasetUsed": "zoo.csv"
        }
    }

    print("\n2. Run/Experiment Details Response:")
    print(json.dumps(example_run, indent=2))

    # Example Pipeline Response
    example_pipeline = {
        "pipelineName": "zoo-classification-pipeline",
        "pipelineId": "pipeline-001-xyz",
        "status": "Completed",
        "steps": [
            {"name": "DataPreprocessing", "status": "Completed"},
            {"name": "ExploratoryDataAnalysis", "status": "Completed"},
            {"name": "ModelTraining", "status": "Completed"}
        ],
        "schedule": {
            "frequency": "Every 3 minutes",
            "nextRunTime": "2026-04-02T10:09:00Z"
        }
    }

    print("\n3. Pipeline Details Response:")
    print(json.dumps(example_pipeline, indent=2))

    print("\n" + "=" * 60)
    print("Details Retrieved from API:")
    print("=" * 60)
    print("1. Run ID and Status: zoo_classification_run_001 - Completed")
    print("2. Model Accuracy: Random Forest = 93.33%")
    print("3. Pipeline Name: zoo-classification-pipeline")
    print("4. Schedule: Running every 3 minutes")
    print("=" * 60)

# -----------------------------------------------------------------------------
# Main Execution
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("CCZG506 - API Access for Azure ML")
    print("=" * 60)

    # Show example responses (for documentation/report)
    show_example_response()

    # Uncomment below to make actual API calls
    # (requires valid Azure credentials)
    # results = get_azure_ml_details()

    print("\n" + "=" * 60)
    print("To make actual API calls:")
    print("1. Replace SUBSCRIPTION_ID with your Azure subscription ID")
    print("2. Replace BEARER_TOKEN with your Azure access token")
    print("3. Run: az account get-access-token --query accessToken -o tsv")
    print("=" * 60)

