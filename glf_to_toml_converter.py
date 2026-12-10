import re
import sys
import os

BOUNDING_BOX_PADDING = 0.0  # [m] extra margin on each side of the generated domain
FILLER_2_SCALE = 0.75  # scale relative to its bounding polygon, about the polygon centroid
FILLER_3_SCALE = 0.5  # scale relative to filler_2, about the same polygon centroid
BLEED_PLENUM_PRESSURES = {
    "bleed_body_cowl_shock_intersection": 7000.0,
    "bleed_body_mid_internal_compression": 100000.0,
    "bleed_body_throat_upstream_of_sd": 135000.0,
    "bleed_body_throat_downstream_of_sd": 135000.0,
    "bleed_cowl_mid_internal_compression": 105000.0,
    "bleed_cowl_throat_upstream_of_sd": 130000.0,
    "bleed_cowl_throat_downstream_of_sd": 130000.0,
}

def deduplicate_vertices(vertices, tol=1e-12):
    """
    Removes consecutive duplicate vertices within a given floating-point tolerance.
    Also handles wrap-around duplicates (if the last vertex equals the first vertex).
    """
    if not vertices:
        return []
    
    unique_pts = [vertices[0]]
    for pt in vertices[1:]:
        last_pt = unique_pts[-1]
        if abs(pt[0] - last_pt[0]) > tol or abs(pt[1] - last_pt[1]) > tol:
            unique_pts.append(pt)
            
    # Check wrap-around (if polygon ends with its start point, remove the duplicate)
    if len(unique_pts) > 1:
        first_pt = unique_pts[0]
        last_pt = unique_pts[-1]
        if abs(first_pt[0] - last_pt[0]) <= tol and abs(first_pt[1] - last_pt[1]) <= tol:
            unique_pts.pop()
            
    return unique_pts

def convert_glf_to_toml(glf_filepath="inlet_geometry.glf", output_filepath="scramjet_parts.toml", 
                        cx=10.75825271470164, cy=-2.1851747301311106, 
                        y_max=None, y_min=None):
    if not os.path.exists(glf_filepath):
        print(f"Error: Could not find input file '{glf_filepath}'")
        return

    with open(glf_filepath, 'r') as f:
        content = f.read()

    # Parse Tcl 'set segs_<NAME> [list ...]' blocks across multiline definitions
    lines = content.splitlines()
    blocks = {}
    current_name = None
    current_lines = []

    for line in lines:
        match = re.search(r'set\s+segs_(\w+)\s+\[list', line)
        if match:
            if current_name:
                blocks[current_name] = " ".join(current_lines)
            current_name = match.group(1)
            current_lines = [line]
        elif current_name:
            current_lines.append(line)
            if line.strip().endswith(']]'):
                blocks[current_name] = " ".join(current_lines)
                current_name = None
    if current_name:
        blocks[current_name] = " ".join(current_lines)

    fixed_filler_vertices = [
        (2.3205957235717420, 0.4105666685753429),
        (4.5209481869228725, 0.0),
        (4.5209481869228725, 1.3851747301311106),
        (2.3205957235717420, 1.3851747301311106),
    ]
    ignored_keywords = ["bnd"]#, "outflow", "after_throat"]
    points_by_name = {}
    all_points = []
    for name, list_str in blocks.items():
        pt_matches = re.findall(r'\{([^{}]+)\}', list_str)
        pts = []
        for point in pt_matches:
            values = [float(value) for value in point.strip().split()]
            if len(values) >= 2:
                pts.append((values[0] - cx, values[1] - cy))
        if pts:
            points_by_name[name] = pts
            if not any(keyword in name.lower() for keyword in ignored_keywords):
                all_points.extend(pts)

    def find_connector(prefix):
        matches = [name for name in points_by_name if name.lower().startswith(prefix)]
        if len(matches) > 1:
            raise ValueError(f"Expected at most one connector starting with '{prefix}', found {len(matches)}.")
        return matches[0] if matches else None

    def connector_is_exported(name):
        return name is not None and not any(kw in name.lower() for kw in ignored_keywords)

    source_container = find_connector("wall_body_internal_before_bleed_1")
    target_container = find_connector("wall_body_after_throat_bleed_to_engine")
    include_filler_1 = connector_is_exported(source_container)
    include_filler_2 = connector_is_exported(target_container)
    if include_filler_1:
        all_points.extend(fixed_filler_vertices)

    if not all_points:
        raise ValueError(f"No geometry points found in '{glf_filepath}'.")

    padding = float(BOUNDING_BOX_PADDING)
    if padding < 0.0:
        raise ValueError("BOUNDING_BOX_PADDING must be non-negative.")

    base_x_min = min(x for x, _ in all_points)
    base_x_max = max(x for x, _ in all_points)
    base_y_min = min(y for _, y in all_points)
    base_y_max = max(y for _, y in all_points)
    if y_min is not None:
        base_y_min = min(base_y_min, float(y_min))
    if y_max is not None:
        base_y_max = max(base_y_max, float(y_max))

    center_x = 0.5 * (base_x_min + base_x_max)
    center_y = 0.5 * (base_y_min + base_y_max)
    domain_x_min = base_x_min - center_x - padding
    domain_x_max = base_x_max - center_x + padding
    domain_y_min = base_y_min - center_y - padding
    domain_y_max = base_y_max - center_y + padding
    domain_width = domain_x_max - domain_x_min
    domain_height = domain_y_max - domain_y_min

    cowl_points = next(
        (
            points for name, points in points_by_name.items()
            if name.lower().startswith(("wall_", "bleed_")) and "cowl" in name.lower()
        ),
        None,
    )
    if cowl_points is None:
        raise ValueError("A WALL_cowl or BLEED_cowl connector is required for inflow_lower_ramp.")
    cowl_lip_x = cowl_points[0][0] - center_x
    cowl_lip_y = cowl_points[0][1] - center_y

    def filled_region_polygon(name):
        points = points_by_name[name]
        boundary_y = domain_y_max + center_y
        polygon = points + [(points[-1][0], boundary_y), (points[0][0], boundary_y)]
        return deduplicate_vertices(polygon)

    def scale_polygon_about_centroid(polygon, scale, name):
        scale = float(scale)
        if not 0.0 < scale < 1.0:
            raise ValueError(f"{name} scale must be greater than 0 and less than 1.")

        twice_area = 0.0
        centroid_x_sum = 0.0
        centroid_y_sum = 0.0
        for index, (x0, y0) in enumerate(polygon):
            x1, y1 = polygon[(index + 1) % len(polygon)]
            cross = x0 * y1 - x1 * y0
            twice_area += cross
            centroid_x_sum += (x0 + x1) * cross
            centroid_y_sum += (y0 + y1) * cross
        if abs(twice_area) <= 1e-12:
            raise ValueError(f"Cannot scale degenerate polygon '{name}'.")

        centroid_x = centroid_x_sum / (3.0 * twice_area)
        centroid_y = centroid_y_sum / (3.0 * twice_area)
        return [
            (
                centroid_x + scale * (x - centroid_x),
                centroid_y + scale * (y - centroid_y),
            )
            for x, y in polygon
        ]

    filler_2_vertices = None
    filler_3_vertices = None
    if include_filler_2:
        target_polygon = filled_region_polygon(target_container)
        filler_2_polygon = scale_polygon_about_centroid(target_polygon, FILLER_2_SCALE, "FILLER_2_SCALE")
        filler_2_vertices = [
            (x - center_x, y - center_y) for x, y in filler_2_polygon
        ]
        filler_3_polygon = scale_polygon_about_centroid(
            filler_2_polygon, FILLER_3_SCALE, "FILLER_3_SCALE"
        )
        filler_3_vertices = [
            (x - center_x, y - center_y) for x, y in filler_3_polygon
        ]

    def format_vertices(vertices):
        return "\n".join(f"    [{x:.16f}, {y:.16f}], " for x, y in vertices)

    inflow_lower_vertices = [
        (domain_x_min, cowl_lip_y),
        (cowl_lip_x, cowl_lip_y),
        (cowl_lip_x, domain_y_min),
        (domain_x_min, domain_y_min),
    ]
    filler_vertices = [(x - center_x, y - center_y) for x, y in fixed_filler_vertices]

    geometry_blocks = []
    bc_blocks = []

    header = f'''# Scramjet Inlet Configuration (Auto-generated from {glf_filepath})
# All coordinates are centered on the bounding box of the input elements.

[scene]
name = "scramjet_chris"
domain_size = [{domain_width:.16f}, {domain_height:.16f}]

[run]
print_interval = 0.0005
end_time = 0.03

[integrator]
min_refinement_level = 2
max_refinement_level = 10
max_refinement_level_geom = 13
refinement_radius = 3.0
error_threshold = [0.02, 0.04]
error_weights = [1.0, 0.001, 0.001, 0.00001]
max_cfl = 0.4

[model.reference_values]
Ma = 4.0
vel_angle = 0.0
L = 2.0
rho = 0.07135783318181242
p = 4464.28577923745
Re = 11825472.261800922
p_plenum_ratio = 0.9

[initial_condition]
type = "uniform"
value = "reference"
'''

    static_geometry_blocks = [
        "\n".join([
            '[[geometry]]',
            'name = "inflow_lower_ramp"',
            'shape = "polygon"',
            'vertices = [',
            format_vertices(inflow_lower_vertices),
            ']',
            'boundary = true\n',
        ]),
    ]
    filler_bc_blocks = []
    if include_filler_1:
        static_geometry_blocks.append("\n".join([
            '[[geometry]]',
            'name = "filler_1"',
            'shape = "polygon"',
            'vertices = [',
            format_vertices(filler_vertices),
            ']',
            'boundary = true\n',
        ]))
        filler_bc_blocks.append(
            '[boundary_conditions.filler_1]\ntype = "wall"\nslip = "freeslip"\n'
        )
    if include_filler_2:
        static_geometry_blocks.append("\n".join([
            '[[geometry]]',
            'name = "filler_2"',
            'shape = "polygon"',
            'vertices = [',
            format_vertices(filler_2_vertices),
            ']',
            'boundary = true\n',
        ]))
        filler_bc_blocks.append(
            '[boundary_conditions.filler_2]\ntype = "wall"\nslip = "freeslip"\n'
        )
        static_geometry_blocks.append("\n".join([
            '[[geometry]]',
            'name = "filler_3"',
            'shape = "polygon"',
            'vertices = [',
            format_vertices(filler_3_vertices),
            ']',
            'boundary = true\n',
        ]))
        filler_bc_blocks.append(
            '[boundary_conditions.filler_3]\ntype = "wall"\nslip = "freeslip"\n'
        )

    ignored_count = 0
    processed_count = 0

    for name, source_points in points_by_name.items():
        name_lower = name.lower()

        # Filter out elements matching any ignored keyword
        if any(kw in name_lower for kw in ignored_keywords):
            ignored_count += 1
            print(f"Ignoring element: '{name}'")
            continue

        pts = [(x - center_x, y - center_y) for x, y in source_points]

        processed_count += 1

        # Top wall (body/ramp) fills upwards to y_max; Bottom wall (cowl) fills downwards to y_min
        is_top = any(k in name_lower for k in ["body", "ramp"])
        boundary_y = domain_y_max if is_top else domain_y_min

        first_x = pts[0][0]
        last_x = pts[-1][0]

        # Construct volume polygon: Curve points + Domain boundary closure corners
        polygon = pts + [(last_x, boundary_y), (first_x, boundary_y)]

        # Deduplicate consecutive identical vertices
        polygon = deduplicate_vertices(polygon)

        # Generate TOML geometry entry
        block_lines = [f'[[geometry]]', f'name = "{name}"', f'shape = "polygon"', 'vertices = [']
        for vx, vy in polygon:
            block_lines.append(f'    [{vx:.16f}, {vy:.16f}],')
        block_lines.append(']')
        block_lines.append('boundary = true\n')
        geometry_blocks.append("\n".join(block_lines))

        # Generate Boundary Condition entry
        if name_lower.startswith("bleed_"):
            p_plenum = BLEED_PLENUM_PRESSURES.get(name_lower)
            if p_plenum is None:
                raise ValueError(f"No p_plenum value is configured for bleed connector '{name}'.")
            bc_blocks.append(
                f'[boundary_conditions.{name}]\ntype = "bleed"\nbleed_coeff = 0.4\n'
                f'p_plenum = {p_plenum:.1f}\n'
            )
        else:
            bc_blocks.append(f'[boundary_conditions.{name}]\ntype = "wall"\nslip = "freeslip"\n')

        domain_bcs = '''[boundary_conditions.inflow_lower_ramp]
type = "wall"
slip = "freeslip"

[boundary_conditions.X.neg]
type = "inflow"
fade_in = 0.0

[boundary_conditions.X.pos]
type = "outflow"

[boundary_conditions.Y.neg]
type = "wall"
slip = "freeslip"

[boundary_conditions.Y.pos]
type = "wall"
slip = "freeslip"
'''

    full_toml = (
        header + "\n"
        + "\n".join(static_geometry_blocks) + "\n"
        + "\n".join(geometry_blocks) + "\n"
        + "\n".join(bc_blocks) + "\n"
        + "\n".join(filler_bc_blocks) + "\n"
        + domain_bcs
    )

    with open(output_filepath, 'w') as f:
        f.write(full_toml)

    print(
        f"Successfully generated '{output_filepath}': {processed_count} processed, "
        f"{ignored_count} elements ignored. "
        f"Bounding box: {domain_width:.6g} x {domain_height:.6g} m "
        f"(padding {padding:.6g} m per side)."
    )

if __name__ == "__main__":
    glf_file = sys.argv[1] if len(sys.argv) > 1 else "inlet_geometry.glf"
    out_file = sys.argv[2] if len(sys.argv) > 2 else "scramjet_chris_full.toml"
    convert_glf_to_toml(glf_file, out_file)