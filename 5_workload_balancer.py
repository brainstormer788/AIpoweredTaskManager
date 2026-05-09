import pandas as pd

def assign_task(category, priority, current_workloads):
    """
    Workload Balancing heuristic logic.
    Args:
        category (str): The predicted category of the task
        priority (str): The predicted priority (High, Medium, Low)
        current_workloads (dict): A dictionary tracking how many active tasks each user has,
                                  and their specialization.
                                  e.g., {'Alice': {'load': 2, 'specialty': 'Bug'}, ...}
    Returns:
        str: Assigned Username
    """
    candidates = []
    
    # Filter candidates by their specialty matches first
    for user, metrics in current_workloads.items():
        if metrics['specialty'] == category or metrics['specialty'] == 'Fullstack':
            candidates.append(user)
            
    if not candidates:
        # If no specialty matches, everyone is a candidate
        candidates = list(current_workloads.keys())
        
    # Sort candidates by current workload (least loaded first)
    candidates.sort(key=lambda u: current_workloads[u]['load'])
    
    # Select the least loaded candidate
    assigned_user = candidates[0]
    
    # In a real app we would update the DB. We just simulate it here.
    # current_workloads[assigned_user]['load'] += 1
    
    return assigned_user

if __name__ == "__main__":
    print("Step 5: Workload Balancing Logic")
    # Simulation
    mock_db = {
        'Alice': {'load': 5, 'specialty': 'Bug'},
        'Bob': {'load': 2, 'specialty': 'Feature'},
        'Charlie': {'load': 0, 'specialty': 'Documentation'},
        'Diana': {'load': 3, 'specialty': 'Refactor'}
    }
    
    print("\nCurrent User Database:")
    for k, v in mock_db.items():
        print(f"User: {k:10} Load: {v['load']:2}   Specialty: {v['specialty']}")
        
    examples = [('Bug', 'High'), ('Feature', 'Medium'), ('Documentation', 'Low')]
    for cat, pri in examples:
        user = assign_task(cat, pri, mock_db)
        print(f"\nIncoming Task: [{cat}] Priority: [{pri}]")
        print(f"-> Best assigned user: {user}")

