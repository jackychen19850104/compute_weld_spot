#include "compute_weld_spot.h"
#include "axis8_cloud_transform.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <exception>
#include <pcl/ModelCoefficients.h>
#include <pcl/PointIndices.h>
#include <pcl/features/normal_3d.h>
#include <pcl/filters/radius_outlier_removal.h>
#include <pcl/filters/statistical_outlier_removal.h>
#include <pcl/io/pcd_io.h>
#include <pcl/io/ply_io.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/sample_consensus/method_types.h>
#include <pcl/sample_consensus/model_types.h>
#include <pcl/search/kdtree.h>
#include <pcl/segmentation/region_growing.h>
#include <pcl/segmentation/sac_segmentation.h>
#include <pcl/visualization/point_cloud_color_handlers.h>
#include <pcl/visualization/pcl_visualizer.h>
#include <unordered_map>
#include <utility>
#include <vector>




bool loadPointCloud(const std::string& filePath,
	pcl::PointCloud<pcl::PointXYZ>& pointCloud)
{
	pointCloud.clear();

	std::string extension = std::filesystem::path(filePath).extension().string();
	std::transform(extension.begin(), extension.end(), extension.begin(),
		[](unsigned char character) {
			return static_cast<char>(std::tolower(character));
		});

	int loadResult = -1;
	if (extension == ".pcd")
	{
		loadResult = pcl::io::loadPCDFile<pcl::PointXYZ>(filePath, pointCloud);
	}
	else if (extension == ".ply")
	{
		loadResult = pcl::io::loadPLYFile<pcl::PointXYZ>(filePath, pointCloud);
	}

	if (loadResult != 0)
	{
		pointCloud.clear();
		return false;
	}

	return true;
}

bool savePointCloud(const std::string& filePath,
	const pcl::PointCloud<pcl::PointXYZ>& pointCloud)
{
	const std::filesystem::path outputPath(filePath);
	if (outputPath.empty())
	{
		std::cerr << "Cannot save point cloud: output path is empty.\n";
		return false;
	}

	try
	{
		const std::filesystem::path parentPath = outputPath.parent_path();
		if (!parentPath.empty())
		{
			std::filesystem::create_directories(parentPath);
		}
		return pcl::io::savePCDFileBinary(filePath, pointCloud) == 0;
	}
	catch (const std::exception& error)
	{
		std::cerr << "Cannot save point cloud to '" << filePath
			<< "': " << error.what() << '\n';
		return false;
	}
}

axis8::PointCloud convertToAxis8PointCloud(
	const pcl::PointCloud<pcl::PointXYZ>& pointCloud)
{
	axis8::PointCloud convertedPointCloud;
	convertedPointCloud.reserve(pointCloud.size());
	for (const auto& point : pointCloud)
	{
		convertedPointCloud.push_back({ point.x, point.y, point.z });
	}
	return convertedPointCloud;
}

pcl::PointCloud<pcl::PointXYZ> convertToPclPointCloud(
	const axis8::PointCloud& pointCloud)
{
	pcl::PointCloud<pcl::PointXYZ> convertedPointCloud;
	convertedPointCloud.reserve(pointCloud.size());
	for (const auto& point : pointCloud)
	{
		convertedPointCloud.push_back(pcl::PointXYZ(
			static_cast<float>(point.x),
			static_cast<float>(point.y),
			static_cast<float>(point.z)));
	}
	convertedPointCloud.width = static_cast<std::uint32_t>(convertedPointCloud.size());
	convertedPointCloud.height = 1;
	convertedPointCloud.is_dense = false;
	return convertedPointCloud;
}

pcl::PointCloud<pcl::PointXYZ> transformPointCloudToRobotBase(
	double x_mm, double y_mm, double z_mm,
	double rx_deg, double ry_deg, double rz_deg,
	const std::string& pointCloudPath,
	const axis8::Matrix4d& handEye)
{
	const std::array<double, 6> pose{ x_mm, y_mm, z_mm, rx_deg, ry_deg, rz_deg };
	for (double value : pose)
	{
		if (!std::isfinite(value))
		{
			throw std::invalid_argument("Robot pose contains NaN or infinity");
		}
	}
	if (pointCloudPath.empty())
	{
		throw std::invalid_argument("Point cloud path is empty");
	}

	for (const auto& row : handEye.values)
	{
		for (double value : row)
		{
			if (!std::isfinite(value))
			{
				throw std::invalid_argument("Hand-eye matrix contains NaN or infinity");
			}
		}
	}
	for (int column = 0; column < 4; ++column)
	{
		const double expected = column == 3 ? 1.0 : 0.0;
		if (std::abs(handEye[3][column] - expected) > 1e-8)
		{
			throw std::invalid_argument("Hand-eye matrix last row must be 0 0 0 1");
		}
	}
	for (int row = 0; row < 3; ++row)
	{
		for (int column = 0; column < 3; ++column)
		{
			double dot = 0.0;
			for (int index = 0; index < 3; ++index)
			{
				dot += handEye[index][row] * handEye[index][column];
			}
			const double expected = row == column ? 1.0 : 0.0;
			if (!std::isfinite(dot) || std::abs(dot - expected) > 1e-5)
			{
				throw std::invalid_argument("Hand-eye rotation is not orthonormal");
			}
		}
	}
	const double determinant =
		handEye[0][0] * (handEye[1][1] * handEye[2][2] - handEye[1][2] * handEye[2][1]) -
		handEye[0][1] * (handEye[1][0] * handEye[2][2] - handEye[1][2] * handEye[2][0]) +
		handEye[0][2] * (handEye[1][0] * handEye[2][1] - handEye[1][1] * handEye[2][0]);
	if (!std::isfinite(determinant) || std::abs(determinant - 1.0) > 1e-5)
	{
		throw std::invalid_argument("Hand-eye rotation determinant must be +1");
	}

	constexpr double pi = 3.14159265358979323846;
	const double rx = rx_deg * pi / 180.0;
	const double ry = ry_deg * pi / 180.0;
	const double rz = rz_deg * pi / 180.0;
	const double sx = std::sin(rx);
	const double cx = std::cos(rx);
	const double sy = std::sin(ry);
	const double cy = std::cos(ry);
	const double sz = std::sin(rz);
	const double cz = std::cos(rz);

	axis8::Matrix4d baseTool0;
	baseTool0[0][0] = cz * cy;
	baseTool0[0][1] = cz * sy * sx - sz * cx;
	baseTool0[0][2] = cz * sy * cx + sz * sx;
	baseTool0[1][0] = sz * cy;
	baseTool0[1][1] = sz * sy * sx + cz * cx;
	baseTool0[1][2] = sz * sy * cx - cz * sx;
	baseTool0[2][0] = -sy;
	baseTool0[2][1] = cy * sx;
	baseTool0[2][2] = cy * cx;
	baseTool0[0][3] = x_mm;
	baseTool0[1][3] = y_mm;
	baseTool0[2][3] = z_mm;

	axis8::Matrix4d baseCamera;
	for (int row = 0; row < 4; ++row)
	{
		for (int column = 0; column < 4; ++column)
		{
			baseCamera[row][column] = 0.0;
			for (int index = 0; index < 4; ++index)
			{
				baseCamera[row][column] += baseTool0[row][index] * handEye[index][column];
			}
			if (!std::isfinite(baseCamera[row][column]))
			{
				throw std::overflow_error("Robot-base camera transform overflow");
			}
		}
	}

	pcl::PointCloud<pcl::PointXYZ> pointCloud;
	if (!loadPointCloud(pointCloudPath, pointCloud))
	{
		throw std::runtime_error("Failed to load point cloud from file: " + pointCloudPath);
	}

	const double maxFloat = std::numeric_limits<float>::max();
	const float nan = std::numeric_limits<float>::quiet_NaN();
	for (auto& point : pointCloud.points)
	{
		if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z))
		{
			point.x = nan;
			point.y = nan;
			point.z = nan;
			pointCloud.is_dense = false;
			continue;
		}

		const double x = baseCamera[0][0] * point.x + baseCamera[0][1] * point.y +
			baseCamera[0][2] * point.z + baseCamera[0][3];
		const double y = baseCamera[1][0] * point.x + baseCamera[1][1] * point.y +
			baseCamera[1][2] * point.z + baseCamera[1][3];
		const double z = baseCamera[2][0] * point.x + baseCamera[2][1] * point.y +
			baseCamera[2][2] * point.z + baseCamera[2][3];
		if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) ||
			std::abs(x) > maxFloat || std::abs(y) > maxFloat || std::abs(z) > maxFloat)
		{
			throw std::overflow_error("Transformed point coordinate overflow");
		}
		point.x = static_cast<float>(x);
		point.y = static_cast<float>(y);
		point.z = static_cast<float>(z);
	}
	return pointCloud;
}
pcl::PointCloud<pcl::PointXYZ> transformPointCloudToRobotBase2(
	double x_mm, double y_mm, double z_mm,
	double rx_deg, double ry_deg, double rz_deg,
	const std::string& pointCloudPath,
	const axis8::Matrix4d& handEye)
{
	const std::array<double, 6> pose{ x_mm, y_mm, z_mm, rx_deg, ry_deg, rz_deg };
	for (double value : pose)
	{
		if (!std::isfinite(value))
		{
			throw std::invalid_argument("Robot pose contains NaN or infinity");
		}
	}
	if (pointCloudPath.empty())
	{
		throw std::invalid_argument("Point cloud path is empty");
	}

	for (const auto& row : handEye.values)
	{
		for (double value : row)
		{
			if (!std::isfinite(value))
			{
				throw std::invalid_argument("Hand-eye matrix contains NaN or infinity");
			}
		}
	}
	for (int column = 0; column < 4; ++column)
	{
		const double expected = column == 3 ? 1.0 : 0.0;
		if (std::abs(handEye[3][column] - expected) > 1e-8)
		{
			throw std::invalid_argument("Hand-eye matrix last row must be 0 0 0 1");
		}
	}
	for (int row = 0; row < 3; ++row)
	{
		for (int column = 0; column < 3; ++column)
		{
			double dot = 0.0;
			for (int index = 0; index < 3; ++index)
			{
				dot += handEye[index][row] * handEye[index][column];
			}
			const double expected = row == column ? 1.0 : 0.0;
			if (!std::isfinite(dot) || std::abs(dot - expected) > 1e-5)
			{
				throw std::invalid_argument("Hand-eye rotation is not orthonormal");
			}
		}
	}
	const double determinant =
		handEye[0][0] * (handEye[1][1] * handEye[2][2] - handEye[1][2] * handEye[2][1]) -
		handEye[0][1] * (handEye[1][0] * handEye[2][2] - handEye[1][2] * handEye[2][0]) +
		handEye[0][2] * (handEye[1][0] * handEye[2][1] - handEye[1][1] * handEye[2][0]);
	if (!std::isfinite(determinant) || std::abs(determinant - 1.0) > 1e-5)
	{
		throw std::invalid_argument("Hand-eye rotation determinant must be +1");
	}

	constexpr double pi = 3.14159265358979323846;
	const double rx = rx_deg * pi / 180.0;
	const double ry = ry_deg * pi / 180.0;
	const double rz = rz_deg * pi / 180.0;
	const double sx = std::sin(rx);
	const double cx = std::cos(rx);
	const double sy = std::sin(ry);
	const double cy = std::cos(ry);
	const double sz = std::sin(rz);
	const double cz = std::cos(rz);

	axis8::Matrix4d baseTool0;
	// Trial convention verified against these two clouds: R = Rx * Ry * Rz.
	baseTool0[0][0] = cy * cz;
	baseTool0[0][1] = -cy * sz;
	baseTool0[0][2] = sy;
	baseTool0[1][0] = cx * sz + sx * sy * cz;
	baseTool0[1][1] = cx * cz - sx * sy * sz;
	baseTool0[1][2] = -sx * cy;
	baseTool0[2][0] = sx * sz - cx * sy * cz;
	baseTool0[2][1] = sx * cz + cx * sy * sz;
	baseTool0[2][2] = cx * cy;
	baseTool0[0][3] = x_mm;
	baseTool0[1][3] = y_mm;
	baseTool0[2][3] = z_mm;

	axis8::Matrix4d baseCamera;
	for (int row = 0; row < 4; ++row)
	{
		for (int column = 0; column < 4; ++column)
		{
			baseCamera[row][column] = 0.0;
			for (int index = 0; index < 4; ++index)
			{
				baseCamera[row][column] += baseTool0[row][index] * handEye[index][column];
			}
			if (!std::isfinite(baseCamera[row][column]))
			{
				throw std::overflow_error("Robot-base camera transform overflow");
			}
		}
	}

	pcl::PointCloud<pcl::PointXYZ> pointCloud;
	if (!loadPointCloud(pointCloudPath, pointCloud))
	{
		throw std::runtime_error("Failed to load point cloud from file: " + pointCloudPath);
	}

	const double maxFloat = std::numeric_limits<float>::max();
	const float nan = std::numeric_limits<float>::quiet_NaN();
	for (auto& point : pointCloud.points)
	{
		if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z))
		{
			point.x = nan;
			point.y = nan;
			point.z = nan;
			pointCloud.is_dense = false;
			continue;
		}

		const double x = baseCamera[0][0] * point.x + baseCamera[0][1] * point.y +
			baseCamera[0][2] * point.z + baseCamera[0][3];
		const double y = baseCamera[1][0] * point.x + baseCamera[1][1] * point.y +
			baseCamera[1][2] * point.z + baseCamera[1][3];
		const double z = baseCamera[2][0] * point.x + baseCamera[2][1] * point.y +
			baseCamera[2][2] * point.z + baseCamera[2][3];
		if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) ||
			std::abs(x) > maxFloat || std::abs(y) > maxFloat || std::abs(z) > maxFloat)
		{
			throw std::overflow_error("Transformed point coordinate overflow");
		}
		point.x = static_cast<float>(x);
		point.y = static_cast<float>(y);
		point.z = static_cast<float>(z);
	}
	return pointCloud;
}

std::vector<TransformedCloudFile> transformPointCloudDirectoryToRobotBase(
	const std::string& directoryPath,
	const axis8::Matrix4d& handEye)
{
	if (directoryPath.empty())
	{
		throw std::invalid_argument("Point cloud directory path is empty");
	}
	const std::filesystem::path directory(directoryPath);
	if (!std::filesystem::is_directory(directory))
	{
		throw std::runtime_error("Point cloud path is not a directory: " + directoryPath);
	}

	const std::filesystem::path robotPath = directory / "ROBOT.txt";
	std::ifstream robotFile(robotPath);
	if (!robotFile)
	{
		throw std::runtime_error("Cannot open robot pose file: " + robotPath.string());
	}
	robotFile.imbue(std::locale::classic());

	std::vector<std::array<double, 6>> robotPoses;
	std::string line;
	std::size_t lineNumber = 0;
	while (std::getline(robotFile, line))
	{
		++lineNumber;
		const std::size_t first = line.find_first_not_of(" \t\r\n");
		if (first == std::string::npos || line[first] == '#')
		{
			continue;
		}

		std::istringstream values(line);
		values.imbue(std::locale::classic());
		std::array<double, 6> pose{};
		if (!(values >> pose[0] >> pose[1] >> pose[2] >> pose[3] >> pose[4] >> pose[5]))
		{
			throw std::runtime_error("Invalid pose at ROBOT.txt line " + std::to_string(lineNumber));
		}
		std::string extra;
		if (values >> extra && (extra.empty() || extra[0] != '#'))
		{
			throw std::runtime_error("Unexpected data at ROBOT.txt line " + std::to_string(lineNumber));
		}
		robotPoses.push_back(pose);
	}
	if (robotFile.bad())
	{
		throw std::runtime_error("Failed reading robot pose file: " + robotPath.string());
	}

	std::vector<std::filesystem::path> pointCloudFiles;
	for (const auto& entry : std::filesystem::directory_iterator(directory))
	{
		if (!entry.is_regular_file())
		{
			continue;
		}

		std::string extension = entry.path().extension().string();
		std::transform(extension.begin(), extension.end(), extension.begin(),
			[](unsigned char value) { return static_cast<char>(std::tolower(value)); });
		if (extension != ".pcd" && extension != ".ply")
		{
			continue;
		}

		std::string stem = entry.path().stem().string();
		std::transform(stem.begin(), stem.end(), stem.begin(),
			[](unsigned char value) { return static_cast<char>(std::tolower(value)); });
		if (stem.size() >= 5 && stem.compare(stem.size() - 5, 5, "_base") == 0)
		{
			continue;
		}
		pointCloudFiles.push_back(entry.path());
	}

	auto naturalLess = [](const std::filesystem::path& leftPath,
		const std::filesystem::path& rightPath)
		{
			const std::string left = leftPath.filename().string();
			const std::string right = rightPath.filename().string();
			std::size_t leftIndex = 0;
			std::size_t rightIndex = 0;
			while (leftIndex < left.size() && rightIndex < right.size())
			{
				const auto leftChar = static_cast<unsigned char>(left[leftIndex]);
				const auto rightChar = static_cast<unsigned char>(right[rightIndex]);
				if (std::isdigit(leftChar) && std::isdigit(rightChar))
				{
					const std::size_t leftStart = leftIndex;
					const std::size_t rightStart = rightIndex;
					while (leftIndex < left.size() &&
						std::isdigit(static_cast<unsigned char>(left[leftIndex])))
					{
						++leftIndex;
					}
					while (rightIndex < right.size() &&
						std::isdigit(static_cast<unsigned char>(right[rightIndex])))
					{
						++rightIndex;
					}

					std::size_t leftSignificant = leftStart;
					std::size_t rightSignificant = rightStart;
					while (leftSignificant + 1 < leftIndex && left[leftSignificant] == '0')
					{
						++leftSignificant;
					}
					while (rightSignificant + 1 < rightIndex && right[rightSignificant] == '0')
					{
						++rightSignificant;
					}

					const std::size_t leftDigits = leftIndex - leftSignificant;
					const std::size_t rightDigits = rightIndex - rightSignificant;
					if (leftDigits != rightDigits)
					{
						return leftDigits < rightDigits;
					}
					const int numberComparison = left.compare(
						leftSignificant, leftDigits, right, rightSignificant, rightDigits);
					if (numberComparison != 0)
					{
						return numberComparison < 0;
					}
					const std::size_t leftRun = leftIndex - leftStart;
					const std::size_t rightRun = rightIndex - rightStart;
					if (leftRun != rightRun)
					{
						return leftRun < rightRun;
					}
					continue;
				}

				const int leftLower = std::tolower(leftChar);
				const int rightLower = std::tolower(rightChar);
				if (leftLower != rightLower)
				{
					return leftLower < rightLower;
				}
				++leftIndex;
				++rightIndex;
			}
			return left < right;
		};
	std::sort(pointCloudFiles.begin(), pointCloudFiles.end(), naturalLess);

	if (pointCloudFiles.empty())
	{
		throw std::runtime_error("No PCD or PLY input clouds found in: " + directoryPath);
	}
	if (pointCloudFiles.size() != robotPoses.size())
	{
		throw std::runtime_error(
			"Point cloud count (" + std::to_string(pointCloudFiles.size()) +
			") does not match ROBOT.txt pose count (" +
			std::to_string(robotPoses.size()) + ")");
	}

	std::vector<TransformedCloudFile> transformedClouds;
	transformedClouds.reserve(pointCloudFiles.size());
	for (std::size_t index = 0; index < pointCloudFiles.size(); ++index)
	{
		const auto& pose = robotPoses[index];
		auto transformed = transformPointCloudToRobotBase2(
			pose[0], pose[1], pose[2], pose[3], pose[4], pose[5],
			pointCloudFiles[index].string(), handEye);
		transformedClouds.push_back({
			pointCloudFiles[index].filename().string(), std::move(transformed) });
	}
	return transformedClouds;
}

void visualizePointCloud(const pcl::PointCloud<pcl::PointXYZ>& pointCloud)
{
	if (pointCloud.empty())
	{
		return;
	}

	pcl::visualization::PCLVisualizer viewer("Point Cloud Viewer");
	viewer.addPointCloud<pcl::PointXYZ>(pointCloud.makeShared(), "pointCloud");
	viewer.addCoordinateSystem(1.0);
	viewer.initCameraParameters();
	viewer.spin();
}

void visualizeColoredPointCloud(
	const pcl::PointCloud<pcl::PointXYZRGB>& pointCloud)
{
	if (pointCloud.empty())
	{
		return;
	}

	pcl::visualization::PCLVisualizer viewer("Region Growing Clusters");
	viewer.addPointCloud<pcl::PointXYZRGB>(
		pointCloud.makeShared(), "region_growing_clusters");
	viewer.addCoordinateSystem(1.0);
	viewer.initCameraParameters();
	viewer.spin();
}

pcl::PointCloud<pcl::PointXYZ> filterPointCloudByWeldSegments(
	const pcl::PointCloud<pcl::PointXYZ>& pointCloud,
	const std::vector<std::pair<pcl::PointXYZ, pcl::PointXYZ>>& pointPairs,
	double extensionDistance,
	double cylinderRadius)
{
	const double cylinderRadiusSquared = cylinderRadius * cylinderRadius;

	struct CylinderAxis
	{
		double startX;
		double startY;
		double startZ;
		double directionX;
		double directionY;
		double directionZ;
		double length;
	};

	std::vector<CylinderAxis> cylinderAxes;
	cylinderAxes.reserve(pointPairs.size());

	for (const auto& pointPair : pointPairs)
	{
		const auto& startPoint = pointPair.first;
		const auto& endPoint = pointPair.second;
		const double directionX = static_cast<double>(endPoint.x) - startPoint.x;
		const double directionY = static_cast<double>(endPoint.y) - startPoint.y;
		const double directionZ = static_cast<double>(endPoint.z) - startPoint.z;
		const double segmentLength = std::sqrt(
			directionX * directionX + directionY * directionY + directionZ * directionZ);

		if (segmentLength <= 1e-6)
		{
			continue;
		}

		const double unitX = directionX / segmentLength;
		const double unitY = directionY / segmentLength;
		const double unitZ = directionZ / segmentLength;
		cylinderAxes.push_back({
			startPoint.x - extensionDistance * unitX,
			startPoint.y - extensionDistance * unitY,
			startPoint.z - extensionDistance * unitZ,
			unitX,
			unitY,
			unitZ,
			segmentLength + 2.0 * extensionDistance
			});
	}

	pcl::PointCloud<pcl::PointXYZ> filteredPointCloud;
	filteredPointCloud.reserve(pointCloud.size());
	for (const auto& point : pointCloud)
	{
		bool insideAnyCylinder = false;
		for (const auto& axis : cylinderAxes)
		{
			const double offsetX = static_cast<double>(point.x) - axis.startX;
			const double offsetY = static_cast<double>(point.y) - axis.startY;
			const double offsetZ = static_cast<double>(point.z) - axis.startZ;
			const double axialPosition = offsetX * axis.directionX
				+ offsetY * axis.directionY + offsetZ * axis.directionZ;

			if (axialPosition < 0.0 || axialPosition > axis.length)
			{
				continue;
			}

			const double radialX = offsetX - axialPosition * axis.directionX;
			const double radialY = offsetY - axialPosition * axis.directionY;
			const double radialZ = offsetZ - axialPosition * axis.directionZ;
			if (radialX * radialX + radialY * radialY + radialZ * radialZ
				<= cylinderRadiusSquared)
			{
				insideAnyCylinder = true;
				break;
			}
		}

		if (insideAnyCylinder)
		{
			filteredPointCloud.push_back(point);
		}
	}

	return filteredPointCloud;
}

RegionGrowingResult segmentPointCloudByRegionGrowing(
	const pcl::PointCloud<pcl::PointXYZ>& pointCloud,
	int numberOfNeighbours,
	int minClusterSize,
	int maxClusterSize,
	float smoothnessThresholdDegrees,
	float curvatureThreshold)
{
	RegionGrowingResult result;
	if (pointCloud.empty())
	{
		return result;
	}

	pcl::PointCloud<pcl::PointXYZ>::Ptr inputCloud = pointCloud.makeShared();
	pcl::PointCloud<pcl::Normal>::Ptr normals(
		new pcl::PointCloud<pcl::Normal>);
	pcl::search::KdTree<pcl::PointXYZ>::Ptr tree(
		new pcl::search::KdTree<pcl::PointXYZ>);
	pcl::NormalEstimation<pcl::PointXYZ, pcl::Normal> normalEstimator;
	normalEstimator.setInputCloud(inputCloud);
	normalEstimator.setSearchMethod(tree);
	normalEstimator.setKSearch(numberOfNeighbours);
	normalEstimator.compute(*normals);

	constexpr float pi = 3.14159265358979323846f;
	const float smoothnessThresholdRadians =
		smoothnessThresholdDegrees * pi / 180.0f;
	pcl::RegionGrowing<pcl::PointXYZ, pcl::Normal> regionGrowing;
	regionGrowing.setMinClusterSize(minClusterSize);
	regionGrowing.setMaxClusterSize(maxClusterSize);
	regionGrowing.setSearchMethod(tree);
	regionGrowing.setNumberOfNeighbours(numberOfNeighbours);
	regionGrowing.setInputCloud(inputCloud);
	regionGrowing.setInputNormals(normals);
	regionGrowing.setSmoothnessThreshold(smoothnessThresholdRadians);
	regionGrowing.setCurvatureThreshold(curvatureThreshold);
	regionGrowing.extract(result.clusters);
	result.coloredCloud = regionGrowing.getColoredCloud();

	return result;
}

std::vector<pcl::PointCloud<pcl::PointXYZRGB>> selectLargestRegionGrowingClusters(
	const RegionGrowingResult& segmentationResult,
	std::size_t clusterCount)
{
	std::vector<pcl::PointCloud<pcl::PointXYZRGB>> selectedClouds;
	if (!segmentationResult.coloredCloud || clusterCount == 0)
	{
		return selectedClouds;
	}

	const auto& coloredCloud = *segmentationResult.coloredCloud;

	std::vector<const pcl::PointIndices*> orderedClusters;
	orderedClusters.reserve(segmentationResult.clusters.size());
	for (const auto& cluster : segmentationResult.clusters)
	{
		orderedClusters.push_back(&cluster);
	}
	std::stable_sort(orderedClusters.begin(), orderedClusters.end(),
		[](const pcl::PointIndices* left, const pcl::PointIndices* right) {
			return left->indices.size() > right->indices.size();
		});

	const std::size_t selectedClusterCount =
		std::min(clusterCount, orderedClusters.size());
	selectedClouds.reserve(selectedClusterCount);

	for (std::size_t i = 0; i < selectedClusterCount; ++i)
	{
		pcl::PointCloud<pcl::PointXYZRGB> selectedCloud;
		selectedCloud.header = coloredCloud.header;
		selectedCloud.sensor_origin_ = coloredCloud.sensor_origin_;
		selectedCloud.sensor_orientation_ = coloredCloud.sensor_orientation_;
		selectedCloud.is_dense = coloredCloud.is_dense;
		selectedCloud.reserve(orderedClusters[i]->indices.size());
		for (const int pointIndex : orderedClusters[i]->indices)
		{
			if (pointIndex < 0
				|| static_cast<std::size_t>(pointIndex) >= coloredCloud.size())
			{
				continue;
			}

			selectedCloud.push_back(
				coloredCloud[static_cast<std::size_t>(pointIndex)]);
		}
		selectedClouds.push_back(std::move(selectedCloud));
	}

	return selectedClouds;
}

bool fitPlaneParameters(
	const pcl::PointCloud<pcl::PointXYZRGB>& pointCloud,
	PlaneParameters& planeParameters,
	double distanceThreshold,
	int maxIterations)
{
	if (pointCloud.size() < 3 || distanceThreshold <= 0.0 || maxIterations <= 0)
	{
		return false;
	}

	pcl::SACSegmentation<pcl::PointXYZRGB> segmentation;
	segmentation.setOptimizeCoefficients(true);
	segmentation.setModelType(pcl::SACMODEL_PLANE);
	segmentation.setMethodType(pcl::SAC_RANSAC);
	segmentation.setMaxIterations(maxIterations);
	segmentation.setDistanceThreshold(distanceThreshold);
	segmentation.setInputCloud(pointCloud.makeShared());

	pcl::PointIndices inliers;
	pcl::ModelCoefficients coefficients;
	segmentation.segment(inliers, coefficients);
	if (inliers.indices.size() < 3 || coefficients.values.size() < 4)
	{
		return false;
	}

	const double a = coefficients.values[0];
	const double b = coefficients.values[1];
	const double c = coefficients.values[2];
	const double d = coefficients.values[3];
	const double normalLength = std::sqrt(a * a + b * b + c * c);
	if (normalLength <= 1e-12)
	{
		return false;
	}

	planeParameters = {
		a / normalLength,
		b / normalLength,
		c / normalLength,
		d / normalLength
	};
	return true;
}

bool calculatePlaneIntersectionLine(
	const PlaneParameters& firstPlane,
	const PlaneParameters& secondPlane,
	LineParameters& intersectionLine)
{
	const double directionX = firstPlane.b * secondPlane.c
		- firstPlane.c * secondPlane.b;
	const double directionY = firstPlane.c * secondPlane.a
		- firstPlane.a * secondPlane.c;
	const double directionZ = firstPlane.a * secondPlane.b
		- firstPlane.b * secondPlane.a;
	const double directionLengthSquared = directionX * directionX
		+ directionY * directionY + directionZ * directionZ;
	if (directionLengthSquared <= 1e-12)
	{
		return false;
	}

	const double vectorX = secondPlane.d * firstPlane.a
		- firstPlane.d * secondPlane.a;
	const double vectorY = secondPlane.d * firstPlane.b
		- firstPlane.d * secondPlane.b;
	const double vectorZ = secondPlane.d * firstPlane.c
		- firstPlane.d * secondPlane.c;
	const double pointX = (vectorY * directionZ - vectorZ * directionY)
		/ directionLengthSquared;
	const double pointY = (vectorZ * directionX - vectorX * directionZ)
		/ directionLengthSquared;
	const double pointZ = (vectorX * directionY - vectorY * directionX)
		/ directionLengthSquared;
	const double directionLength = std::sqrt(directionLengthSquared);

	intersectionLine.point = pcl::PointXYZ(
		static_cast<float>(pointX),
		static_cast<float>(pointY),
		static_cast<float>(pointZ));
	intersectionLine.direction = pcl::PointXYZ(
		static_cast<float>(directionX / directionLength),
		static_cast<float>(directionY / directionLength),
		static_cast<float>(directionZ / directionLength));
	return true;
}

bool fitTwoPlanesAndCalculateIntersectionLine(
	const pcl::PointCloud<pcl::PointXYZRGB>& firstPointCloud,
	const pcl::PointCloud<pcl::PointXYZRGB>& secondPointCloud,
	PlaneParameters& firstPlane,
	PlaneParameters& secondPlane,
	LineParameters& intersectionLine)
{
	if (!fitPlaneParameters(firstPointCloud, firstPlane))
	{
		std::cerr << "Failed to fit the plane for the largest cluster."
			<< std::endl;
		return false;
	}
	if (!fitPlaneParameters(secondPointCloud, secondPlane))
	{
		std::cerr << "Failed to fit the plane for the second-largest cluster."
			<< std::endl;
		return false;
	}

	std::cout << "Plane 1 coefficients (a, b, c, d): "
		<< firstPlane.a << ", " << firstPlane.b << ", "
		<< firstPlane.c << ", " << firstPlane.d << std::endl;
	std::cout << "Plane 2 coefficients (a, b, c, d): "
		<< secondPlane.a << ", " << secondPlane.b << ", "
		<< secondPlane.c << ", " << secondPlane.d << std::endl;

	if (!calculatePlaneIntersectionLine(
		firstPlane, secondPlane, intersectionLine))
	{
		std::cerr << "The fitted planes are parallel or nearly parallel."
			<< std::endl;
		return false;
	}

	std::cout << "Intersection line point: ("
		<< intersectionLine.point.x << ", "
		<< intersectionLine.point.y << ", "
		<< intersectionLine.point.z << "), direction: ("
		<< intersectionLine.direction.x << ", "
		<< intersectionLine.direction.y << ", "
		<< intersectionLine.direction.z << ")" << std::endl;
	return true;
}

IntersectionLineProjectionResult projectPointsNearIntersectionLine(
	const pcl::PointCloud<pcl::PointXYZRGB>& pointCloud,
	const LineParameters& intersectionLine,
	double maxDistanceToLine)
{
	IntersectionLineProjectionResult result;
	result.pointsBeforeProjection.header = pointCloud.header;
	result.pointsBeforeProjection.sensor_origin_ = pointCloud.sensor_origin_;
	result.pointsBeforeProjection.sensor_orientation_ = pointCloud.sensor_orientation_;
	result.pointsBeforeProjection.is_dense = pointCloud.is_dense;
	result.projectedPoints.header = pointCloud.header;
	result.projectedPoints.sensor_origin_ = pointCloud.sensor_origin_;
	result.projectedPoints.sensor_orientation_ = pointCloud.sensor_orientation_;
	result.projectedPoints.is_dense = pointCloud.is_dense;

	const double directionX = intersectionLine.direction.x;
	const double directionY = intersectionLine.direction.y;
	const double directionZ = intersectionLine.direction.z;
	const double directionLength = std::sqrt(
		directionX * directionX + directionY * directionY + directionZ * directionZ);
	if (!std::isfinite(maxDistanceToLine) || maxDistanceToLine < 0.0
		|| directionLength <= 1e-12)
	{
		return result;
	}

	const double unitX = directionX / directionLength;
	const double unitY = directionY / directionLength;
	const double unitZ = directionZ / directionLength;
	const double maxDistanceSquared = maxDistanceToLine * maxDistanceToLine;
	result.pointsBeforeProjection.reserve(pointCloud.size());
	result.projectedPoints.reserve(pointCloud.size());
	for (const auto& point : pointCloud)
	{
		if (!std::isfinite(point.x) || !std::isfinite(point.y)
			|| !std::isfinite(point.z))
		{
			continue;
		}

		const double offsetX = static_cast<double>(point.x) - intersectionLine.point.x;
		const double offsetY = static_cast<double>(point.y) - intersectionLine.point.y;
		const double offsetZ = static_cast<double>(point.z) - intersectionLine.point.z;
		const double linePosition = offsetX * unitX
			+ offsetY * unitY + offsetZ * unitZ;
		const double distanceX = offsetX - linePosition * unitX;
		const double distanceY = offsetY - linePosition * unitY;
		const double distanceZ = offsetZ - linePosition * unitZ;
		if (distanceX * distanceX + distanceY * distanceY + distanceZ * distanceZ
	> maxDistanceSquared)
		{
			continue;
		}

		pcl::PointXYZRGB projectedPoint = point;
		projectedPoint.x = static_cast<float>(
			intersectionLine.point.x + linePosition * unitX);
		projectedPoint.y = static_cast<float>(
			intersectionLine.point.y + linePosition * unitY);
		projectedPoint.z = static_cast<float>(
			intersectionLine.point.z + linePosition * unitZ);
		result.pointsBeforeProjection.push_back(point);
		result.projectedPoints.push_back(projectedPoint);
	}

	return result;
}

bool findProjectionExtremePoints(
	const pcl::PointCloud<pcl::PointXYZRGB>& projectedPoints,
	const LineParameters& intersectionLine,
	pcl::PointXYZ& minimumPoint,
	pcl::PointXYZ& maximumPoint)
{
	const double directionX = intersectionLine.direction.x;
	const double directionY = intersectionLine.direction.y;
	const double directionZ = intersectionLine.direction.z;
	const double directionLength = std::sqrt(
		directionX * directionX + directionY * directionY + directionZ * directionZ);
	if (projectedPoints.size() < 2 || !std::isfinite(directionLength)
		|| directionLength <= 1e-12
		|| !std::isfinite(intersectionLine.point.x)
		|| !std::isfinite(intersectionLine.point.y)
		|| !std::isfinite(intersectionLine.point.z))
	{
		return false;
	}

	const double unitX = directionX / directionLength;
	const double unitY = directionY / directionLength;
	const double unitZ = directionZ / directionLength;
	double minimumProjection = std::numeric_limits<double>::max();
	double maximumProjection = std::numeric_limits<double>::lowest();
	std::size_t validPointCount = 0;
	for (const auto& point : projectedPoints)
	{
		if (!std::isfinite(point.x) || !std::isfinite(point.y)
			|| !std::isfinite(point.z))
		{
			continue;
		}

		const double projection =
			(static_cast<double>(point.x) - intersectionLine.point.x) * unitX
			+ (static_cast<double>(point.y) - intersectionLine.point.y) * unitY
			+ (static_cast<double>(point.z) - intersectionLine.point.z) * unitZ;
		if (projection < minimumProjection)
		{
			minimumProjection = projection;
			minimumPoint = pcl::PointXYZ(point.x, point.y, point.z);
		}
		if (projection > maximumProjection)
		{
			maximumProjection = projection;
			maximumPoint = pcl::PointXYZ(point.x, point.y, point.z);
		}
		++validPointCount;
	}

	return validPointCount >= 2;
}

bool findNearestProjectionExtremePoint(
	const pcl::PointXYZ& pointPairsCoordinate,
	const pcl::PointXYZ& minimumProjectedPoint,
	const pcl::PointXYZ& maximumProjectedPoint,
	pcl::PointXYZ& nearestProjectedPoint)
{
	const auto isFinitePoint = [](const pcl::PointXYZ& point) {
		return std::isfinite(point.x) && std::isfinite(point.y)
			&& std::isfinite(point.z);
		};
	if (!isFinitePoint(pointPairsCoordinate)
		|| !isFinitePoint(minimumProjectedPoint)
		|| !isFinitePoint(maximumProjectedPoint))
	{
		return false;
	}

	const auto squaredDistance = [](const pcl::PointXYZ& firstPoint,
		const pcl::PointXYZ& secondPoint) {
			const double differenceX = static_cast<double>(firstPoint.x) - secondPoint.x;
			const double differenceY = static_cast<double>(firstPoint.y) - secondPoint.y;
			const double differenceZ = static_cast<double>(firstPoint.z) - secondPoint.z;
			return differenceX * differenceX + differenceY * differenceY
				+ differenceZ * differenceZ;
		};

	const double distanceToMinimumSquared =
		squaredDistance(pointPairsCoordinate, minimumProjectedPoint);
	const double distanceToMaximumSquared =
		squaredDistance(pointPairsCoordinate, maximumProjectedPoint);
	nearestProjectedPoint = distanceToMinimumSquared <= distanceToMaximumSquared
		? minimumProjectedPoint
		: maximumProjectedPoint;
	return true;
}

void visualizePlaneCloudsAndIntersectionLine(
	const pcl::PointCloud<pcl::PointXYZRGB>& firstPointCloud,
	const pcl::PointCloud<pcl::PointXYZRGB>& secondPointCloud,
	const pcl::PointCloud<pcl::PointXYZRGB>& pointsBeforeProjection,
	const pcl::PointCloud<pcl::PointXYZRGB>& projectedPoints,
	const LineParameters& intersectionLine)
{
	if (firstPointCloud.empty() && secondPointCloud.empty()
		&& pointsBeforeProjection.empty() && projectedPoints.empty())
	{
		return;
	}

	pcl::visualization::PCLVisualizer viewer(
		"Clusters, Projection and Intersection Line");
	const auto recolorCloud = [](const pcl::PointCloud<pcl::PointXYZRGB>& source,
		std::uint8_t red, std::uint8_t green, std::uint8_t blue) {
			auto displayCloud = source.makeShared();
			for (auto& point : displayCloud->points)
			{
				point.r = red;
				point.g = green;
				point.b = blue;
			}
			return displayCloud;
		};
	const auto addColoredCloud = [&](const pcl::PointCloud<pcl::PointXYZRGB>& source,
		std::uint8_t red, std::uint8_t green, std::uint8_t blue,
		const char* cloudId, double pointSize) {
			if (source.empty())
			{
				return;
			}

			viewer.addPointCloud<pcl::PointXYZRGB>(
				recolorCloud(source, red, green, blue), cloudId);
			viewer.setPointCloudRenderingProperties(
				pcl::visualization::PCL_VISUALIZER_POINT_SIZE, pointSize, cloudId);
		};

	addColoredCloud(firstPointCloud, 0, 128, 255, "largest_cluster", 2.0);
	addColoredCloud(secondPointCloud, 0, 200, 0, "second_largest_cluster", 2.0);
	addColoredCloud(pointsBeforeProjection, 255, 255, 0, "points_before_projection", 5.0);
	addColoredCloud(projectedPoints, 255, 0, 255, "projected_points", 7.0);

	const double directionX = intersectionLine.direction.x;
	const double directionY = intersectionLine.direction.y;
	const double directionZ = intersectionLine.direction.z;
	const double directionLength = std::sqrt(
		directionX * directionX + directionY * directionY + directionZ * directionZ);
	if (directionLength > 1e-12)
	{
		const double unitX = directionX / directionLength;
		const double unitY = directionY / directionLength;
		const double unitZ = directionZ / directionLength;
		double minProjection = std::numeric_limits<double>::max();
		double maxProjection = std::numeric_limits<double>::lowest();
		const auto updateProjectionRange = [&](const auto& pointCloud) {
			for (const auto& point : pointCloud)
			{
				if (!std::isfinite(point.x) || !std::isfinite(point.y)
					|| !std::isfinite(point.z))
				{
					continue;
				}

				const double projection =
					(static_cast<double>(point.x) - intersectionLine.point.x) * unitX
					+ (static_cast<double>(point.y) - intersectionLine.point.y) * unitY
					+ (static_cast<double>(point.z) - intersectionLine.point.z) * unitZ;
				minProjection = std::min(minProjection, projection);
				maxProjection = std::max(maxProjection, projection);
			}
			};
		updateProjectionRange(firstPointCloud);
		updateProjectionRange(secondPointCloud);
		updateProjectionRange(pointsBeforeProjection);
		updateProjectionRange(projectedPoints);

		if (!std::isfinite(minProjection) || !std::isfinite(maxProjection)
			|| minProjection > maxProjection)
		{
			minProjection = -50.0;
			maxProjection = 50.0;
		}
		else if (maxProjection - minProjection <= 1e-6)
		{
			minProjection -= 50.0;
			maxProjection += 50.0;
		}

		const pcl::PointXYZ lineStart(
			static_cast<float>(intersectionLine.point.x + unitX * minProjection),
			static_cast<float>(intersectionLine.point.y + unitY * minProjection),
			static_cast<float>(intersectionLine.point.z + unitZ * minProjection));
		const pcl::PointXYZ lineEnd(
			static_cast<float>(intersectionLine.point.x + unitX * maxProjection),
			static_cast<float>(intersectionLine.point.y + unitY * maxProjection),
			static_cast<float>(intersectionLine.point.z + unitZ * maxProjection));
		viewer.addLine<pcl::PointXYZ>(
			lineStart, lineEnd, 1.0, 0.0, 0.0, "plane_intersection_line");
		viewer.setShapeRenderingProperties(
			pcl::visualization::PCL_VISUALIZER_LINE_WIDTH,
			3.0,
			"plane_intersection_line");
	}

	viewer.addCoordinateSystem(1.0);
	viewer.initCameraParameters();
	viewer.spin();
}

void visualizePointCloudWithExtremeProjectedPoints(
	const pcl::PointCloud<pcl::PointXYZ>& pointCloud,
	const pcl::PointXYZ& minimumProjectedPoint,
	const pcl::PointXYZ& maximumProjectedPoint)
{
	pcl::visualization::PCLVisualizer viewer(
		"Point Cloud and Projected Extreme Points");
	if (!pointCloud.empty())
	{
		const auto pointCloudPtr = pointCloud.makeShared();
		pcl::visualization::PointCloudColorHandlerCustom<pcl::PointXYZ>
			pointCloudColor(pointCloudPtr, 160, 160, 160);
		viewer.addPointCloud<pcl::PointXYZ>(
			pointCloudPtr, pointCloudColor, "pointCloud_load");
		viewer.setPointCloudRenderingProperties(
			pcl::visualization::PCL_VISUALIZER_POINT_SIZE,
			1.0,
			"pointCloud_load");
	}

	double minimumX = std::numeric_limits<double>::max();
	double minimumY = std::numeric_limits<double>::max();
	double minimumZ = std::numeric_limits<double>::max();
	double maximumX = std::numeric_limits<double>::lowest();
	double maximumY = std::numeric_limits<double>::lowest();
	double maximumZ = std::numeric_limits<double>::lowest();
	bool hasFinitePoint = false;
	for (const auto& point : pointCloud)
	{
		if (!std::isfinite(point.x) || !std::isfinite(point.y)
			|| !std::isfinite(point.z))
		{
			continue;
		}

		minimumX = std::min(minimumX, static_cast<double>(point.x));
		minimumY = std::min(minimumY, static_cast<double>(point.y));
		minimumZ = std::min(minimumZ, static_cast<double>(point.z));
		maximumX = std::max(maximumX, static_cast<double>(point.x));
		maximumY = std::max(maximumY, static_cast<double>(point.y));
		maximumZ = std::max(maximumZ, static_cast<double>(point.z));
		hasFinitePoint = true;
	}

	double markerRadius = 0.1;
	if (hasFinitePoint)
	{
		const double rangeX = maximumX - minimumX;
		const double rangeY = maximumY - minimumY;
		const double rangeZ = maximumZ - minimumZ;
		const double cloudDiagonal = std::sqrt(
			rangeX * rangeX + rangeY * rangeY + rangeZ * rangeZ);
		if (std::isfinite(cloudDiagonal))
		{
			markerRadius = std::max(0.1, cloudDiagonal * 0.005);
		}
	}

	viewer.addSphere(minimumProjectedPoint, markerRadius,
		1.0, 0.0, 0.0, "minimum_projected_point");
	viewer.addSphere(maximumProjectedPoint, markerRadius,
		0.0, 0.0, 1.0, "maximum_projected_point");
	viewer.addCoordinateSystem(1.0);
	viewer.initCameraParameters();
	viewer.spin();
}

void visualizePointCloudWithWeldPoint(
	const pcl::PointCloud<pcl::PointXYZ>& pointCloud,
	const pcl::PointXYZ& weldPoint)
{
	if (pointCloud.empty())
	{
		return;
	}

	pcl::visualization::PCLVisualizer viewer("Point Cloud and Weld Point");
	const auto pointCloudPtr = pointCloud.makeShared();
	pcl::visualization::PointCloudColorHandlerCustom<pcl::PointXYZ>
		pointCloudColor(pointCloudPtr, 160, 160, 160);
	viewer.addPointCloud<pcl::PointXYZ>(
		pointCloudPtr, pointCloudColor, "pointCloud");
	viewer.setPointCloudRenderingProperties(
		pcl::visualization::PCL_VISUALIZER_POINT_SIZE,
		1.0,
		"pointCloud");
	viewer.addSphere(weldPoint, 2.0, 1.0, 0.0, 0.0, "nearest_weld_point");
	viewer.addCoordinateSystem(1.0);
	viewer.initCameraParameters();
	viewer.spin();
}

//int main()
//{
//	std::vector<std::pair<pcl::PointXYZ, pcl::PointXYZ>> pointPairs = {
//		//{pcl::PointXYZ(36.143, 19.034, 548.1), pcl::PointXYZ(53.543, -156.89, 554.977)},
//		//{pcl::PointXYZ(28.318, 16.736, 546.162), pcl::PointXYZ(66.978, 203.0566, 571.26)},
//		{pcl::PointXYZ(42.071, 11.249, 547.995), pcl::PointXYZ(-107.323, 172.496, 495.841)},
//		//{pcl::PointXYZ(-4.875, 40.414, 590.472), pcl::PointXYZ(-214.649, -135.541, 495.077)}
//	};
//
//
//	std::vector<std::string> saved_path_;
//	saved_path_.push_back(
//		"./pointcloud/new/2.pcd");
//
//	//
//	pcl::PointCloud<pcl::PointXYZ> pointCloud_load;
//	if (loadPointCloud(saved_path_.front(), pointCloud_load))
//	{
//
//		std::cout << "Point cloud loaded successfully. Number of points: "
//			<< pointCloud_load.size() << std::endl;
//		visualizePointCloud(pointCloud_load);
//
//
//	}
//	else
//	{
//		std::cerr << "Failed to load point cloud from file: "
//			<< saved_path_.front() << std::endl;
//		return -1;
//	}
//
//	//将相机坐标系下的点云转换到世界坐标系下
//	//TODO: Implement the transformation from camera coordinates to world coordinates
//
//	// 初始化一次，保存在业务类成员或长期作用域中。
//	// hand_eye 默认：相机→tool0，平移单位 mm。
//	const std::string urdf_path = "./urdf/axis8_robot.urdf";
//	const axis8::Matrix4d hand_eye{{{
//		{{-0.9999446, 0.0004549, -0.0105193, 121.2100851}},
//		{{-0.0001070, -0.9994537, -0.0330508, 25.6529477}},
//		{{-0.0105286, -0.0330478, 0.9993983, 120.8245652}},
//		{{0.0000000, 0.0000000, 0.0000000, 1.0000000}}
//	}}};
//	//const axis8::Matrix4d inverse_hand_eye =
//	//	axis8::InverseRigidTransform(hand_eye);
//	axis8::CloudTransformer transformer(urdf_path, hand_eye);
//
//	// 每帧调用，不重新读取 URDF 或手眼矩阵。
//	//axis8::RobotState state{};
//	//state.x_mm = 0.0;
//	//state.y_mm = 0.0;
//	//state.joint_angles.fill(0.0);
//	//state.angle_unit = axis8::AngleUnit::Degrees;
//// axis8::HandEyeDirection::FlangeToCamera 表示 tool0 → 相机
//// axis8::LengthUnit::Millimeters 表示平移单位为毫米
//// 所有 CloudTransformer 构造函数均接受此 Convention 参数
//// 用于统一方向约定，避免混淆
//// 原始 hand_eye 矩阵已按 Rᵀ 与 −Rᵀt 构造，方向正确
//// 注释中已说明方向约定，匹配 CloudTransformer 要求
//
//
//	//axis8::KinematicsInput input;
//	//input.source = axis8::KinematicsSource::RobotForwardKinematics;
//
//
//	axis8::RobotState state{
//	-917, -500,
//	//{-48.0, 13.0, -2.0, 3.0, -96.0, -32.0},
//	{-76.0, 10, -5, 3, -96., -16.0},
//	axis8::AngleUnit::Degrees
//	};
//
//
//
//	const axis8::PointCloud camera_cloud_mm =
//		convertToAxis8PointCloud(pointCloud_load);
//	auto result = transformer.Transform(camera_cloud_mm, state);
//
//	// 保存基座坐标系点云，单位 mm
//	axis8::SaveBaseCloudMm(
//		"./pointcloud/base_cloud2.pcd",
//		result.base_cloud_mm,true);
//
//
//	const auto& world_cloud_mm = result.world_cloud_mm;
//	pointCloud_load = convertToPclPointCloud(world_cloud_mm);
//	visualizePointCloud(pointCloud_load);
//	//保存点云
//	const std::string output_point_cloud_path =
//		"./pointcloud/world_point_cloud2.pcd";
//	if (!savePointCloud(output_point_cloud_path, pointCloud_load))
//	{
//		std::cerr << "Failed to save point cloud to file: "
//			<< output_point_cloud_path << std::endl;
//		return -1;
//	}
//	std::cout << "Point cloud saved to: " << output_point_cloud_path
//		<< std::endl;
//
//	//焊缝区域切割
//	//1计算roi区域
//	pointCloud_load = filterPointCloudByWeldSegments(pointCloud_load, pointPairs,20,20);
//	std::cout << "Points retained inside weld cylinders: "
//		<< pointCloud_load.size() << std::endl;
//	visualizePointCloud(pointCloud_load);
//	//2区域生长分割roi区域
//	const RegionGrowingResult segmentationResult =
//		segmentPointCloudByRegionGrowing(pointCloud_load,30, pointCloud_load.size()/5.0, pointCloud_load.size(), 4.0,1.0);
//	std::cout << "Region growing cluster count: "
//		<< segmentationResult.clusters.size() << std::endl;
//	for (std::size_t i = 0; i < segmentationResult.clusters.size(); ++i)
//	{
//		std::cout << "Cluster " << i << " point count: "
//			<< segmentationResult.clusters[i].indices.size() << std::endl;
//	}
//
//	if (segmentationResult.coloredCloud)
//	{
//		visualizeColoredPointCloud(*segmentationResult.coloredCloud);
//	}
//
//	//3找到最大的两个点云
//	std::vector<pcl::PointCloud<pcl::PointXYZRGB>>  largestClusterClouds =
//		selectLargestRegionGrowingClusters(segmentationResult, 2);
//	if (largestClusterClouds.size() < 2)
//	{
//		std::cerr << "At least two clusters are required to fit two planes."
//			<< std::endl;
//		return -1;
//	}
//
//	PlaneParameters firstPlane;
//	PlaneParameters secondPlane;
//	LineParameters intersectionLine;
//	if (!fitTwoPlanesAndCalculateIntersectionLine(
//		largestClusterClouds[0], largestClusterClouds[1],
//		firstPlane, secondPlane, intersectionLine))
//	{
//		return -1;
//	}
//
//
//	//4计算焊缝点
//	constexpr std::size_t selectedClusterIndex =1;
//	constexpr double maxDistanceToIntersectionLine = 3.0;
//	if (selectedClusterIndex >= largestClusterClouds.size())
//	{
//		std::cerr << "Selected cluster index is out of range." << std::endl;
//		return -1;
//	}
//
//	const IntersectionLineProjectionResult projectionResult =
//		projectPointsNearIntersectionLine(
//		largestClusterClouds[selectedClusterIndex],
//		intersectionLine,
//		maxDistanceToIntersectionLine);
//	std::cout << "Projected point count from cluster "
//		<< selectedClusterIndex << ": "
//		<< projectionResult.projectedPoints.size() << std::endl;
//
//	visualizePlaneCloudsAndIntersectionLine(
//		largestClusterClouds[0],
//		largestClusterClouds[1],
//		projectionResult.pointsBeforeProjection,
//		projectionResult.projectedPoints,
//		intersectionLine);
//
//
//	pcl::PointXYZ minimumProjectedPoint;
//	pcl::PointXYZ maximumProjectedPoint;
//	if (findProjectionExtremePoints(
//		projectionResult.projectedPoints,
//		intersectionLine,
//		minimumProjectedPoint,
//		maximumProjectedPoint))
//	{
//		std::cout << "Projected extreme points: ("
//			<< minimumProjectedPoint.x << ", "
//			<< minimumProjectedPoint.y << ", "
//			<< minimumProjectedPoint.z << ") and ("
//			<< maximumProjectedPoint.x << ", "
//			<< maximumProjectedPoint.y << ", "
//			<< maximumProjectedPoint.z << ")" << std::endl;
//		visualizePointCloudWithExtremeProjectedPoints(
//			pointCloud_load,
//			minimumProjectedPoint,
//			maximumProjectedPoint);
//	}
//	else
//	{
//		std::cerr << "At least two valid projected points are required to find extremes."
//			<< std::endl;
//	}
//
//	//5
//
//	return 0;
//}
std::vector<pcl::PointXYZ> processWeldSpotPointCloudDirectory(
	const std::vector<std::pair<pcl::PointXYZ, pcl::PointXYZ>>& pointPairs,
	const std::string& pointCloudDirectory,
	const std::string& outputPointCloudDirectory,
	const axis8::Matrix4d& handEye,
	std::vector<WeldSpotProcessingResult>& processingResults)
{
	processingResults.clear();
	if (pointPairs.empty())
	{
		throw std::runtime_error("At least one weld point pair is required.");
	}

	std::vector<TransformedCloudFile> transformedClouds;
	try
	{
		transformedClouds = transformPointCloudDirectoryToRobotBase(
			pointCloudDirectory, handEye);
	}
	catch (const std::exception& error)
	{
		throw std::runtime_error(
			std::string("Failed to transform point cloud directory: ")
			+ error.what());
	}

	const std::filesystem::path outputDirectory(outputPointCloudDirectory);
	const std::array<const pcl::PointXYZ*, 2> weldPoints = {
		&pointPairs.front().first, &pointPairs.front().second
	};
	std::vector<pcl::PointXYZ> weldpoints;
	weldpoints.reserve(transformedClouds.size());
	processingResults.reserve(transformedClouds.size());
	std::size_t weldPointIndex = 0;
	for (auto& result : transformedClouds)
	{
		const std::filesystem::path sourceName(result.sourceFileName);
		const std::string outputPointCloudPath =
			(outputDirectory / (sourceName.stem().string() + "_base.pcd")).string();
		if (!savePointCloud(outputPointCloudPath, result.pointCloud))
		{
			throw std::runtime_error(
				"Failed to save transformed point cloud to file: "
				+ outputPointCloudPath);
		}
		std::cout << "Transformed point cloud saved to: "
			<< outputPointCloudPath << std::endl;

		result.pointCloud = filterPointCloudByWeldSegments(
			result.pointCloud, pointPairs, 20, 20);
		std::cout << "Points retained inside weld cylinders: "
			<< result.pointCloud.size() << std::endl;
		//visualizePointCloud(result.pointCloud);

		RegionGrowingResult segmentationResult =
			segmentPointCloudByRegionGrowing(
				result.pointCloud, 30, result.pointCloud.size() / 6.0,
				result.pointCloud.size(), 4.0, 1.0);
		std::cout << "Region growing cluster count: "
			<< segmentationResult.clusters.size() << std::endl;
		for (std::size_t i = 0; i < segmentationResult.clusters.size(); ++i)
		{
			std::cout << "Cluster " << i << " point count: "
				<< segmentationResult.clusters[i].indices.size() << std::endl;
		}
		//if (segmentationResult.coloredCloud)
		//{
		//	visualizeColoredPointCloud(*segmentationResult.coloredCloud);
		//}

		std::vector<pcl::PointCloud<pcl::PointXYZRGB>> largestClusterClouds =
			selectLargestRegionGrowingClusters(segmentationResult, 2);
		if (largestClusterClouds.size() < 2)
		{
			throw std::runtime_error(
				"At least two clusters are required to fit two planes.");
		}

		PlaneParameters firstPlane;
		PlaneParameters secondPlane;
		LineParameters intersectionLine;
		if (!fitTwoPlanesAndCalculateIntersectionLine(
			largestClusterClouds[0], largestClusterClouds[1],
			firstPlane, secondPlane, intersectionLine))
		{
			throw std::runtime_error(
				"Failed to fit two planes or calculate their intersection line.");
		}

		constexpr std::size_t selectedClusterIndex = 1;
		constexpr double maxDistanceToIntersectionLine = 5.0;
		if (selectedClusterIndex >= largestClusterClouds.size())
		{
			throw std::runtime_error("Selected cluster index is out of range.");
		}

		IntersectionLineProjectionResult projectionResult =
			projectPointsNearIntersectionLine(
				largestClusterClouds[selectedClusterIndex],
				intersectionLine,
				maxDistanceToIntersectionLine);
		std::cout << "Projected point count from cluster "
			<< selectedClusterIndex << ": "
			<< projectionResult.projectedPoints.size() << std::endl;
		//visualizePlaneCloudsAndIntersectionLine(
		//	largestClusterClouds[0],
		//	largestClusterClouds[1],
		//	projectionResult.pointsBeforeProjection,
		//	projectionResult.projectedPoints,
		//	intersectionLine);

		pcl::PointXYZ minimumProjectedPoint;
		pcl::PointXYZ maximumProjectedPoint;
		if (!findProjectionExtremePoints(
			projectionResult.projectedPoints,
			intersectionLine,
			minimumProjectedPoint,
			maximumProjectedPoint))
		{
			std::cerr << "At least two valid projected points are required to find extremes."
				<< std::endl;
			continue;
		}
		std::cout << "Projected extreme points: ("
			<< minimumProjectedPoint.x << ", "
			<< minimumProjectedPoint.y << ", "
			<< minimumProjectedPoint.z << ") and ("
			<< maximumProjectedPoint.x << ", "
			<< maximumProjectedPoint.y << ", "
			<< maximumProjectedPoint.z << ")" << std::endl;
		//visualizePointCloudWithExtremeProjectedPoints(
		//	result.pointCloud,
		//	minimumProjectedPoint,
		//	maximumProjectedPoint);

		if (weldPointIndex >= weldPoints.size())
		{
			throw std::runtime_error("Weld endpoint index is out of range.");
		}

		std::array<pcl::PointXYZ, 2> nearestProjectedPoints;
		for (std::size_t i = 0; i < weldPoints.size(); ++i)
		{
			if (!findNearestProjectionExtremePoint(
				*weldPoints[i],
				minimumProjectedPoint,
				maximumProjectedPoint,
				nearestProjectedPoints[i]))
			{
				throw std::runtime_error(
					"Failed to find nearest projected point for weld endpoint "
					+ std::to_string(i + 1) + ".");
			}
		}
		weldpoints.push_back(nearestProjectedPoints[weldPointIndex]);

		//显示每次计算的焊缝点
		//visualizePointCloudWithWeldPoint(
		//	result.pointCloud,
		//	nearestProjectedPoints[weldPointIndex]);


		WeldSpotProcessingResult frameResult;
		frameResult.sourceFileName = result.sourceFileName;
		frameResult.filteredPointCloud = std::move(result.pointCloud);
		frameResult.coloredCloud = std::move(segmentationResult.coloredCloud);
		frameResult.largestClusterClouds = std::move(largestClusterClouds);
		frameResult.projectionResult = std::move(projectionResult);
		frameResult.intersectionLine = intersectionLine;
		frameResult.minimumProjectedPoint = minimumProjectedPoint;
		frameResult.maximumProjectedPoint = maximumProjectedPoint;
		frameResult.nearestProjectedPoints.first = nearestProjectedPoints[0];
		frameResult.nearestProjectedPoints.second = nearestProjectedPoints[1];
		processingResults.push_back(std::move(frameResult));
		++weldPointIndex;
	}




	return weldpoints;
}

int main()
{

	std::vector<std::pair<pcl::PointXYZ, pcl::PointXYZ>> pointPairs = {
		//{pcl::PointXYZ(36.143, 19.034, 548.1), pcl::PointXYZ(53.543, -156.89, 554.977)},
		//{pcl::PointXYZ(28.318, 16.736, 546.162), pcl::PointXYZ(66.978, 203.0566, 571.26)},
		//{pcl::PointXYZ(42.071, 11.249, 547.995), pcl::PointXYZ(-107.323, 172.496, 495.841)},
		//{pcl::PointXYZ(-4.875, 40.414, 590.472), pcl::PointXYZ(-214.649, -135.541, 495.077)}
		//{pcl::PointXYZ(1051.180, -273.235, -15.345), pcl::PointXYZ(1053.44,5.58, -10.73)}
		{pcl::PointXYZ(1080.39,111.609,  -8.20106),pcl::PointXYZ(1075.91, -118.028,-7.62537)}
		//{pcl::PointXYZ(1072.4, 111.765,-8.43492), pcl::PointXYZ(1067.82,-117.991,  -7.77927)}

	};

	const std::string pointCloudDirectory =
		R"(D:\project\compute_weld_spot\compute_weld_spot\pointcloud\2026-12-10\2)";
	const std::string outputPointCloudDirectory =
		R"(D:\project\compute_weld_spot\compute_weld_spot\pointcloud\2026-12-10\2\output)";
	const axis8::Matrix4d handEye{ {{
		{{0.9496377, -0.0256226, 0.3123007, -108.5948348}},
		{{-0.0046254, 0.9953964, 0.0957319, -180.2673756}},
		{{ -0.3133159, -0.0923552, 0.9451474, 243.6077188}},
		{{0.0000000, 0.0000000, 0.0000000, 1.0000000}}
	}} };

	std::vector<WeldSpotProcessingResult> processingResults;
	std::vector<pcl::PointXYZ> weldpoints;
	try
	{
		weldpoints = processWeldSpotPointCloudDirectory(
			pointPairs,
			pointCloudDirectory,
			outputPointCloudDirectory,
			handEye,
			processingResults);
	}
	catch (const std::exception& error)
	{
		std::cerr << error.what() << std::endl;
		return -1;
	}

	for (std::size_t i = 0; i < weldpoints.size(); ++i)
	{
		visualizePointCloudWithWeldPoint(
			processingResults[i].filteredPointCloud,
			weldpoints[i]);

		std::cout << "Nearest projected point to the weld point: ("
			<< weldpoints[i].x << ", "
			<< weldpoints[i].y << ", "
			<< weldpoints[i].z << ")" << std::endl;
	}

	return 0;
}