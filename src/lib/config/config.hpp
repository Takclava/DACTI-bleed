#pragma once

#include <dacti.hpp>

#include <core/util.hpp>

#include <optional>
#include <filesystem>
#include <fstream>
#include <utility>
#include <vector>
#include <toml++/toml.hpp>

#include <model/model.hpp>

#include <config/model_dict.hpp>
#include <config/util.hpp>

#include <scene/scene.hpp>
#include <driver/default_driver.hpp>

#include "geometry_mesh_data.hpp"

namespace dacti::config {

	using boundary_color_t = std::array<unsigned char, 3>;

	struct colored_mesh_ref {
		const scene::mesh* mesh;
		boundary_color_t color;
	};

	inline void write_colored_ply(
		const std::filesystem::path& path,
		const std::vector<colored_mesh_ref>& meshes)
	{
		std::ofstream output(path);
		if (!output.is_open()) {
			throw std::runtime_error(fmt::format("Could not open colored mesh file '{}'", path.string()));
		}

		Eigen::Index vertex_count = 0;
		Eigen::Index face_count = 0;
		for (const auto& entry : meshes) {
			vertex_count += entry.mesh->V.rows();
			face_count += entry.mesh->F.rows();
		}

		output << "ply\n"
			<< "format ascii 1.0\n"
			<< "element vertex " << vertex_count << "\n"
			<< "property double x\n"
			<< "property double y\n"
			<< "property double z\n"
			<< "element face " << face_count << "\n"
			<< "property list uchar int vertex_indices\n"
			<< "property uchar red\n"
			<< "property uchar green\n"
			<< "property uchar blue\n"
			<< "end_header\n";

		for (const auto& entry : meshes) {
			for (Eigen::Index i = 0; i < entry.mesh->V.rows(); ++i) {
				output << entry.mesh->V(i, 0) << ' ' << entry.mesh->V(i, 1) << ' '
					<< entry.mesh->V(i, 2) << '\n';
			}
		}

		Eigen::Index vertex_offset = 0;
		for (const auto& entry : meshes) {
			for (Eigen::Index i = 0; i < entry.mesh->F.rows(); ++i) {
				output << "3 "
					<< vertex_offset + entry.mesh->F(i, 0) << ' '
					<< vertex_offset + entry.mesh->F(i, 1) << ' '
					<< vertex_offset + entry.mesh->F(i, 2)
					<< ' ' << static_cast<unsigned int>(entry.color[0])
					<< ' ' << static_cast<unsigned int>(entry.color[1])
					<< ' ' << static_cast<unsigned int>(entry.color[2]) << '\n';
			}
			vertex_offset += entry.mesh->V.rows();
		}

		if (!output) {
			throw std::runtime_error(fmt::format("Failed writing colored mesh file '{}'", path.string()));
		}
	}

	template<typename Model, typename Integrator, typename Writer>
	void load_and_apply(
		const std::string& scene_file_path, 
		scene::scene<Model>& scn, 
		driver::run_config& rc, 
		Integrator& integrator, 
		Model& model, 
		Writer& writer) 
	{
		std::filesystem::path p = std::filesystem::canonical(scene_file_path);

		std::filesystem::path parent = p.parent_path();

		std::string out_dir = parent / "out";

		toml::table tbl;

		spdlog::info("Reading case file at '{}'...", p.string());

		tbl = toml::parse_file(p.string());

		std::filesystem::create_directories(out_dir);

		auto get_boundary_color = [](toml::node_view<toml::node> boundary_condition) -> boundary_color_t {
			const auto type = boundary_condition["type"].value<std::string>();
			const auto slip = boundary_condition["slip"].value<std::string>();
			if (type && *type == "bleed") {
				return {255, 255, 0};
			}
			if (type && *type == "wall" && slip && *slip == "freeslip") {
				return {255, 0, 0};
			}
			if (type && *type == "wall" && slip && *slip == "noslip") {
				return {0, 0, 255};
			}
			return {180, 180, 180};
		};
		std::vector<std::pair<size_t, boundary_color_t>> colored_mesh_indices;

		scn.name = get_entry<std::string>(tbl, "scene.name");
		scn.active_size = get_entry<vec_t<Model::NumDims>>(tbl, "scene.domain_size");

		scn.side_length = scn.active_size.maxCoeff();

		scn.out_dir = out_dir;


		rc.io_interval = get_entry<scalar_t>(tbl, "run.print_interval");
		rc.end_time = get_entry<scalar_t>(tbl, "run.end_time");
		rc.signal_time = get_entry<scalar_t>(tbl, "run.signal_time", -1.0);
		rc.convergence_tol = get_entry<scalar_t>(tbl, "run.steady_tol", -1.0);

		scn.ref_error = get_entry<vec2_t>(tbl, "integrator.error_threshold");
		scn.min_refinement_level = get_entry<size_t>(tbl, "integrator.min_refinement_level");
		scn.max_refinement_level = get_entry<size_t>(tbl, "integrator.max_refinement_level");
		scn.max_refinement_level_geom = get_entry<size_t>(tbl, "integrator.max_refinement_level_geom", scn.max_refinement_level);
		scn.refinement_radius = get_entry<scalar_t>(tbl, "integrator.refinement_radius", 2.0);

		model_dict<Model> dict(tbl["model"]);
		scn.initial_condition = dict.parse_initial_condition(tbl["initial_condition"]);
		scn.reference_state = dict.get_primitive_ref();
		scn.reference_velocity = dict.get_velocity_ref();
		scn.reference_density = dict.get_density_ref();

		integrator.max_cfl = get_entry<scalar_t>(tbl, "integrator.max_cfl");
		integrator.max_dt = get_entry<scalar_t>(tbl, "integrator.max_dt", rc.io_interval);
		integrator.error_estimator.weights = get_entry<typename Model::primitive_t>(tbl, "integrator.error_weights", Model::primitive_t::One());
		
		std::array<std::string, 3> DIM_NAMES = {"X", "Y", "Z"};

		for(int dim = 0; dim < Model::NumDims; dim++) {
			if(auto type = tbl["boundary_conditions"][DIM_NAMES[dim]]["type"].value<std::string>()) {
				if(*type == "periodic") {
					// Don't have to do anything
				}

			} else {

				typename scene::scene<Model>::bc_t neg = dict.parse_boundary_condition(tbl["boundary_conditions"][DIM_NAMES[dim]]["neg"]);
				typename scene::scene<Model>::bc_t pos = dict.parse_boundary_condition(tbl["boundary_conditions"][DIM_NAMES[dim]]["pos"]);

				scn.domain_boundary_conditions[dim] = {neg, pos};
			}
		}

		std::unordered_map<std::string, scene::transform> transforms;

		if (tbl.contains("geometry")) {
			tbl["geometry"].as_array()->for_each([&](toml::table geom) {

				std::string name = geom["name"].as_string()->get();
				std::string type = get_entry<std::string>(geom, "type", "solid");

				scene::transform t;
				t.rotation 	  = get_entry<vec3_t>(geom, "rotation", vec3_t::Zero());
				t.scaling 	  = get_entry<vec3_t>(geom, "scaling", vec3_t::One());
				t.translation = get_entry<vec3_t>(geom, "translation", vec3_t::Zero());

				bool is_boundary = false;
				std::string as_domain_boundary = get_entry<std::string>(geom, "as_domain_boundary", "none");
				if (type == "solid") is_boundary = true;

				if(geom["path"]) {
					std::string path = geom["path"].as_string()->get();
					std::filesystem::path file_path = parent / path;

					std::string mp = std::filesystem::canonical(file_path).string();

					spdlog::info("Reading mesh file at '{}'...", mp);

					geometry::mesh_data mesh_data(mp);

					toml::table geo = *geom.as_table();

					mesh_data.is_smooth = get_entry<bool>(geo, "smooth", true);
	
					auto mesh_group = scene::process_mesh_data(mesh_data, t, true);
					const auto color = get_boundary_color(tbl["boundary_conditions"][name]);

					spdlog::info("Loading boundary mesh {}...", file_path.string());
					spdlog::info("Contained {} objects.", mesh_group.size());

					for (int i = 0; auto mesh: mesh_group) {
#ifdef NDEBUG
						igl::writeSTL(fmt::format("{}/{}_component_{}.stl", out_dir, name, i), mesh.V, mesh.F, mesh.VN);
#endif
						i++;
					}
					
					const size_t first_mesh_index = scn.mesh_objects.size();
					if (is_boundary)
						scn.add_mesh_group(mesh_group, type, dict.parse_boundary_condition(tbl["boundary_conditions"][name]));
					else
						scn.add_mesh_group(mesh_group, type, std::nullopt);
					if (is_boundary) {
						for (size_t i = 0; i < mesh_group.size(); ++i) {
							colored_mesh_indices.emplace_back(first_mesh_index + i, color);
						}
					}

				} else if(geom["shape"]) {	// 2D Geometries
					geometry::mesh_data mesh_data(*geom.as_table());

					auto mesh_group = scene::process_mesh_data(mesh_data, t, false, false);
					auto color = get_boundary_color(tbl["boundary_conditions"][name]);
					if (as_domain_boundary != "none") {
						const size_t delimiter = as_domain_boundary.find(".");
						const std::string dim = as_domain_boundary.substr(0, delimiter);
						const std::string dir = as_domain_boundary.substr(delimiter + 1);
						color = get_boundary_color(tbl["boundary_conditions"][dim][dir]);
					}

					for (int i = 0; auto mesh: mesh_group) {
#ifdef NDEBUG
						igl::writeSTL(fmt::format("{}/{}_component_{}.stl", out_dir, name, i), mesh.V, mesh.F, mesh.VN);
#endif
						i++;
					}

					const size_t first_mesh_index = scn.mesh_objects.size();
					if (as_domain_boundary != "none") {
						size_t delimiter = as_domain_boundary.find(".");
						std::string dim = as_domain_boundary.substr(0, delimiter);
						std::string dir = as_domain_boundary.substr(delimiter + 1);

						scn.add_mesh_group(mesh_group, type, dict.parse_boundary_condition(tbl["boundary_conditions"][dim][dir]));
					}
					else if (is_boundary)
						scn.add_mesh_group(mesh_group, type, dict.parse_boundary_condition(tbl["boundary_conditions"][name]));
					else
						scn.add_mesh_group(mesh_group, type, std::nullopt);
					if (as_domain_boundary != "none" || is_boundary) {
						for (size_t i = 0; i < mesh_group.size(); ++i) {
							colored_mesh_indices.emplace_back(first_mesh_index + i, color);
						}
					}

				} else {
					spdlog::error("Geometry '{}' needs to either have an associated file path or a shape.");
					throw std::runtime_error("Undefined Geometry");
				}

				if(transforms.contains(name)) {
					spdlog::warn("Duplicate Object name: {}", name);
				}

				transforms[name] = t;


			});
		}

#ifdef NDEBUG
		std::vector<colored_mesh_ref> colored_meshes;
		colored_meshes.reserve(colored_mesh_indices.size());
		for (const auto& [mesh_index, color] : colored_mesh_indices) {
			colored_meshes.push_back({&scn.mesh_objects[mesh_index].m, color});
		}
		if (!colored_meshes.empty()) {
			write_colored_ply(
				fmt::format("{}/{}_boundaries_colored.ply", out_dir, scn.name),
				colored_meshes);
		}
#endif

		if(tbl.contains("refinement_zone")) {
			tbl["refinement_zone"].as_array()->for_each([&](toml::table zone) {
				scene::transform t;
				if (zone["transform_like"])
					t = transforms[zone["transform_like"].as_string()->get()];

				scn.zones.emplace_back(
					get_entry<vec3_t>(zone, "start"), 
					get_entry<vec3_t>(zone, "end"), 
					t, 
					get_entry<size_t>(zone, "max_refinement_level")
				);
			});
		}

		writer.out_dir = out_dir;
	}
}