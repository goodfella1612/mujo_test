import mujoco
from mujoco import viewer
import time

# Path to your MuJoCo XML model (make sure assets are relative or absolute correctly)
xml_path = "top_scene.xml"

# Load model and data
model = mujoco.MjModel.from_xml_path(xml_path)
data = mujoco.MjData(model)

joint_names = []
for i in range(model.njnt):
    joint_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
    if joint_name:  # Check if a name exists (some joints might not be explicitly named)
        joint_names.append(joint_name)

lowers, uppers = model.jnt_range[1:].T
print("Joint limits (lower, upper):", lowers.shape, uppers.shape)
print("List of joints:", joint_names)

# Get ground geom ID for filtering
ground_geom_id = None
for i in range(model.ngeom):
    geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i)
    if geom_name == "floor":
        ground_geom_id = i
        print(f"Found ground geom 'floor' with ID: {ground_geom_id}")
        break

if ground_geom_id is None:
    print("Warning: No ground geom named 'floor' found. Will print all collisions.")

def print_non_ground_collisions(model, data):
    """Print all collisions that don't involve the ground"""
    if data.ncon > 0:  # Check if there are any contacts
        for i in range(data.ncon):
            contact = data.contact[i]
            geom1_id = contact.geom1
            geom2_id = contact.geom2
            
            # Skip collisions involving the ground
            if ground_geom_id is not None and (geom1_id == ground_geom_id or geom2_id == ground_geom_id):
                continue
            
            # Get geom names
            geom1_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom1_id)
            geom2_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom2_id)
            
            # Get body names (geoms belong to bodies)
            body1_id = model.geom_bodyid[geom1_id]
            body2_id = model.geom_bodyid[geom2_id]
            body1_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body1_id)
            body2_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body2_id)
            
            # Print collision details
            print(f"COLLISION: {body1_name}[{geom1_name}] <-> {body2_name}[{geom2_name}]")
            print(f"  Contact position: [{contact.pos[0]:.4f}, {contact.pos[1]:.4f}, {contact.pos[2]:.4f}]")
            print(f"  Contact distance: {contact.dist:.4f}")
            print(f"  Contact normal: [{contact.frame[0]:.3f}, {contact.frame[1]:.3f}, {contact.frame[2]:.3f}]")
            print("-" * 50)

# Launch viewer (GUI window)
with viewer.launch_passive(model, data) as gui:
    print("✅ Viewer launched. Press ESC to quit.")
    print("Monitoring collisions (excluding ground contacts)...")
    print("=" * 60)
    
    step_counter = 0
    collision_check_interval = 10  # Check collisions every N steps to reduce spam
    
    # Step and render simulation
    while gui.is_running():
        mujoco.mj_step(model, data)
        
        # Check for collisions periodically
        if step_counter % collision_check_interval == 0:
            print_non_ground_collisions(model, data)
        
        gui.sync()
        step_counter += 1
        time.sleep(0.001)