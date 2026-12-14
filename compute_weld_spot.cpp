/* ===========================================================================
 *  compute_weld_spot.cpp  ——  焊接点（焊缝位置）计算
 * ===========================================================================
 *
 *  【这个文件解决什么问题】
 *   相机拍到的点云在"相机坐标系"，机器人只认"基座坐标系"。
 *   本程序把点云搬进基座坐标系，再从里面精确算出一个焊接点坐标，
 *   交给机器人去走位。
 *
 *  【整体流水线】（七步，每一步都在把信息收敛得更确定）
 *
 *   几万个相机点云点
 *        │
 *        ├─(0) 变换  → 统一到机器人坐标系（可对比、可控制）
 *        │        T_base_camera（全局坐标系） = T_base_tool0（机械臂工具坐标系（法兰盘）） × T_tool0_camera(相机坐标系)
 *        │        函数：transformPointCloudToRobotBase2()
 *        │              transformPointCloudDirectoryToRobotBase()
 *        │
 *        ├─(1) 裁剪  → 从几万点砍到 2000 点（去掉无关信息）
 *        │        围绕焊缝线段造一个圆柱，只留圆柱内的点
 *        │        函数：filterPointCloudByWeldSegments()
 *        │
 *        ├─(2) 分割  → 按"面的朝向"把点分组成若干平面簇
 *        │        先估每个点的法线，再用区域生长把朝向相近的点粘在一起
 *        │        函数：segmentPointCloudByRegionGrowing()
 *        │              selectLargestRegionGrowingClusters()
 *        │
 *        ├─(3) 拟合  → 每个簇 → 一个数学平面 a*x+b*y+c*z+d=0
 *        │        RANSAC 抗噪声拟合
 *        │        函数：fitPlaneParameters()
 *        │
 *        ├─(4) 求交  → 两个平面 → 一条直线（就是焊缝线）
 *        │        方向 = 两个法向量叉积
 *        │        函数：calculatePlaneIntersectionLine()
 *        │              fitTwoPlanesAndCalculateIntersectionLine()
 *        │
 *        ├─(5) 投影  → 线上的散点 → 沿焊缝方向的两个端点
 *        │        把距交线 5mm 内的点正交投影到线上，取两端极值
 *        │        函数：projectPointsNearIntersectionLine()
 *        │              findProjectionExtremePoints()
 *        │
 *        └─(6) 选择  → 两个端点 → 一个最终焊接点坐标 (x,y,z)
 *                选离给定焊缝坐标更近的那个端点
 *                函数：findNearestProjectionExtremePoint()
 *
 *  【总调度】
 *    processWeldSpotPointCloudDirectory() 把第 1~6 步串成一条流水线。
 *    main() 只是给它准备参数并展示结果。
 *
 *  【新手调试建议】
 *    所有 visualize* 函数都已实现，但 main() 里默认被注释掉了。
 *    调试时请逐个打开它们，用肉眼确认每一步的结果是否正确，
 *    排查顺序：变换 → 裁剪 → 分割 → 交线。前一步错了后面全废。
 *
 *  【依赖】
 *    · PCL（点云库）：IO、法线估计、区域生长、RANSAC、可视化
 *    · axis8::CloudTransformer 等（本项目自带的机器人库，见 axis8_cloud_transform.h）
 * =========================================================================== */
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

'''
整体步骤：几万个相机点
   ↓ 变换     → 统一到机器人坐标系（可对比、可控制）
   ↓ 裁剪     → 从几万点砍到 2000 点（去掉无关信息）
   ↓ 分割     → 按朝向把点分组成"面"
   ↓ 拟合     → 面 → 数学平面（3 个参数）
   ↓ 求交     → 两个平面 → 一条线（2 个参数）
   ↓ 投影     → 线上一堆点 → 两个端点（6 个数字）
   ↓ 选择     → 两个端点 → 一个坐标
'''


/* ---------------------------------------------------------------------------
 * 【工具】loadPointCloud —— 从磁盘读一个 PCD / PLY 点云文件 
 * ---------------------------------------------------------------------------
 * 做什么：
 *   1. 看扩展名决定用哪个加载器（.pcd 用 loadPCDFile，.ply 用 loadPLYFile）
 *   2. 失败就把点云清空并返回 false，不留半截数据
 *
 * 输入： filePath    文件路径
 * 输出： pointCloud  读取到的点云（失败时为空）
 * 返回： true = 成功
 *
 * 注意：扩展名先统一转成小写，所以 .PCD / .Pcd 也能认。
 * --------------------------------------------------------------------------- */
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

/* ---------------------------------------------------------------------------
 * 【工具】savePointCloud —— 把点云存成二进制 PCD
 * ---------------------------------------------------------------------------
 * 做什么：
 *   保存前自动创建父目录（std::filesystem::create_directories），
 *   这样输出路径的文件夹不存在也不会报错。
 *
 * 为什么用二进制 PCD：文件小、读写快，调试时用 CloudCompare 就能打开看。
 * --------------------------------------------------------------------------- */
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

/* ---------------------------------------------------------------------------
 * 【工具】convertToAxis8PointCloud —— PCL 点云 → axis8 点云
 * ---------------------------------------------------------------------------
 * 两个库的点类型不通用，各自有自己的 struct，所以需要逐个搬一遍。
 * Coordinate 原样搬运，单位保持 mm，不缩放。
 * --------------------------------------------------------------------------- */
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

/* ---------------------------------------------------------------------------
 * 【工具】convertToPclPointCloud —— axis8 点云 → PCL 点云
 * ---------------------------------------------------------------------------
 * 反向转换。额外补上 width / height / is_dense 三个字段，
 * 否则 PCL 的很多算法会认为这是个"非法"点云而拒绝处理。
 * --------------------------------------------------------------------------- */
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

/* ---------------------------------------------------------------------------
 * 【第 0 步 · 变换】transformPointCloudToRobotBase —— 相机点云搬到机器人基座系
 *                  （版本 A：旋转顺序 R = Rz * Ry * Rx）
 * ---------------------------------------------------------------------------
 * 核心公式：
 *      T_base_camera = T_base_tool0 × T_tool0_camera
 *      p_base        = T_base_camera · p_camera
 *
 *   其中 T_base_tool0 来自机器人当前位姿（x,y,z + Rx,Ry,Rz），每帧都不同；
 *        T_tool0_camera 是手眼矩阵，标定一次固定不变。
 *
 * 执行顺序：
 *   ① 用 6 个位姿值拼出 baseTool0（4x4 齐次矩阵）
 *   ② baseCamera = baseTool0 × handEye
 *   ③ 读点云，逐点做矩阵乘法搬到基座系
 *
 * 开头那一大段检查在防什么（很重要）：
 *   · 位姿里有 NaN/Inf       → 机器人数据异常
 *   · 手眼矩阵最后一行不是 0 0 0 1 → 抄错了
 *   · 旋转部分不正交 / 行列式 ≠ +1 → 标定数据错，或单位混用（mm 当 m）
 *   · 变换后坐标溢出           → 数值已经不可信
 *   这些检查看似啰嗦，但焊枪走错位置的代价远大于程序报错。
 *
 * ⚠ 注意：本文件里还有一个 ...ToRobotBase2()，旋转顺序是 R = Rx*Ry*Rz，
 *   两者结果完全不同，实际主流程用的是 **版本 2**。
 *   用哪个必须和你的机器人控制器约定一致，不能凭感觉。
 * --------------------------------------------------------------------------- */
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
/* ---------------------------------------------------------------------------
 * 【第 0 步 · 变换】transformPointCloudToRobotBase2 —— 同上，但旋转顺序是
 *                  R = Rx * Ry * Rz
 * ---------------------------------------------------------------------------
 * 与上一个函数的唯一区别：baseTool0 旋转矩阵的 9 个元素写法不同。
 * 代码注释写着 "Trial convention verified against these two clouds"，
 * 说明这个约定是拿两组点云试出来的，属于经验值。
 *
 * 主流程 processWeldSpotPointCloudDirectory() 调用的就是本函数。
 *
 * ⚠ 如果换机器人品牌 / 换控制器，这个顺序要重新确认。
 *   矩阵乘法不满足交换律，顺序错了点云会整体歪掉，而且很难看出来。
 * --------------------------------------------------------------------------- */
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

/* ---------------------------------------------------------------------------
 * 【第 0 步 · 变换】transformPointCloudDirectoryToRobotBase —— 批量处理一整个文件夹里所有点云文件，全部转到机器人基坐标系
 *                  这是"多帧拼接"的入口，需要读懂 ROBOT.txt 的配对规则
 * 遍历文件夹，循环调用上面类似的点云转换逻辑，批量把所有点云都转成机器人 base 坐标系，再保存到输出目录。
 * 输出：一批已经对齐到机器人基坐标系的点云文件，适合离线数据集预处理。
 * ---------------------------------------------------------------------------
 * 目录要求：
 *      目录/
 *        ├── 1.pcd        第 1 帧点云
 *        ├── 2.pcd        第 2 帧
 *        ├── ...
 *        └── ROBOT.txt    每帧对应的机器人位姿
 *
 * ROBOT.txt 格式（空白分隔，单位 mm 和 度）：
 *      x y z Rx Ry Rz
 *      # 以 # 开头的行是注释，会被跳过
 *
 * 配对规则（最容易出错的地方）：
 *   ① 点云文件只扫当前目录（不递归）
 *   ② 按文件名"自然排序" —— 1, 2, 10, 11 而不是 1, 10, 11, 2
 *      这是专门写的 naturalLess，会逐位比较数字大小
 *   ③ 排序后第 N 个文件 ↔ ROBOT.txt 第 N 行
 *   ④ 数量必须完全相等，否则抛异常
 *
 * 被忽略的文件：文件名以 "_base" 结尾的（那是上一次的输出，避免重复处理）
 *
 * 为什么不能少一帧：少一帧就全部错位，第 3 帧会套用第 4 帧的位姿，
 *   结果点云飞到别的地方，肉眼看上去"莫名其妙"。
 * --------------------------------------------------------------------------- */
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

/* ---------------------------------------------------------------------------
 * 【可视化】visualizePointCloud —— 弹窗显示一个点云（默认颜色）
 **调试工具，用来直观验证点云坐标、形状、位置是否正确，比如确认点云有没有成功转到机器人 base 坐标系。**
 * ---------------------------------------------------------------------------
 * 调用 viewer.spin() 阻塞等待：弹出窗口，你可以鼠标旋转、平移查看点云；**只有手动关掉这个窗口，代码才会往下继续跑**。
 * 调试时用它确认"点云到底长什么样、位置对不对"。
 * --------------------------------------------------------------------------- */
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

/* ---------------------------------------------------------------------------
 * 【可视化】visualizeColoredPointCloud —— 显示区域生长后的彩色分类结果
 * ---------------------------------------------------------------------------
 * 每个簇一个颜色，用来肉眼检查：
 *   · 两块板是否被干净地分开了？
 *   · 有没有该分的没分（两板粘成一簇）？
 *   · 有没有不该分的被切碎（一块板碎成多簇）？
 * --------------------------------------------------------------------------- */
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

/* ---------------------------------------------------------------------------
 * 【第 1 步 · 裁剪】filterPointCloudByWeldSegments —— 圆柱 ROI 过滤
 * ---------------------------------------------------------------------------
 * 做什么：
 *   以焊缝线段为轴线，造一个"管道"（圆柱），只保留管道内部的点。
 *
 *       ┌──────────────┐  ← 半径 cylinderRadius
 *   ════╪══════════════╪════════  ← 焊缝线段（圆柱的轴）
 *       └──────────────┘
 *    ←ext→                  ←ext→  （两端各向外延长 extensionDistance）
 *
 * 每个点做一次判断（把偏移量拆成两个分量）：
 *       axial  = (P - 轴起点) · 单位方向     → 沿轴走了多远
 *       radial = (P - 轴起点) - axial·方向    → 垂直轴线有多远
 *
 *       if (axial < 0 或 axial > 总长)   丢掉   // 超出圆柱两端
 *       if (|radial|² > 半径²)           丢掉   // 离轴太远
 *       其余保留
 *
 * 参数怎么定（主流程传入 20, 20）：
 *   · extensionDistance = 20mm：焊缝两端常拍不全，向外各留 20mm 余量
 *   · cylinderRadius    = 20mm：焊缝凹陷/凸起只有几毫米，20mm 够覆盖两侧母材
 *     半径太小 → 点太少，拟合不出平面
 *     半径太大 → 把别的特征带进来，分割会乱
 *
 * 为什么这步要放在最前面：
 *   一帧点云几万个点，焊缝只占 1~2%，先砍掉 95%+ 的无关点，
 *   后面法线估计、区域生长、RANSAC 的计算量会小一个数量级。
 * --------------------------------------------------------------------------- */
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

/* ---------------------------------------------------------------------------
 * 【第 2 步 · 分割】segmentPointCloudByRegionGrowing —— 法线区域生长分割
 * ---------------------------------------------------------------------------
 * 目标：把 ROI 里的点，按"所在面的朝向"分成若干个平面簇。
 *       例如角焊缝的两块板，会分别成为两个簇。
 *
 * 两个阶段：
 *
 *   阶段一：估算法线（NormalEstimation）
 *     对每个点，取最近的 numberOfNeighbours 个邻居（默认 30），
 *     做 PCA 拟出一个小平面，其法向量就是该点的法线。
 *     直观理解：法线就是"这个点所在的面朝向哪边"。
 *
 *   阶段二：区域生长（RegionGrowing）
 *     从一个种子点开始向外蔓延，邻居要同时满足两个条件才被吸收：
 *       ① 法线夹角 < smoothnessThresholdDegrees（主流程传 4°）
 *       ② 曲率 < curvatureThreshold（主流程传 1.0）
 *     长不动了就换下一个种子，直到所有点归类完毕。
 *
 * 参数怎么调：
 *   平滑阈值 4°  → 调大：容忍噪声，但两块板可能被合并成一簇
 *                   调小：分得细，但一块板可能碎成好几块
 *   曲率阈值 1.0 → 调大：弯曲面也当平面
 *                   调小：只认非常平的区域
 *   簇大小上下限 → 过滤掉太小（噪点）和太大（整片背景）的簇
 *
 * 为什么不能直接用 RANSAC 拟合：
 *   点混在一起时，RANSAC 容易找到一个"折中"的平面，两块板都不准。
 *   先把面分开、再各自拟合，才能拿到真实的两个平面。
 *
 * 输出：RegionGrowingResult { clusters 每簇的点索引, coloredCloud 彩色点云 }
 *       彩色点云可以直接丢给 visualizeColoredPointCloud() 看效果。
 * --------------------------------------------------------------------------- */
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

/* ---------------------------------------------------------------------------
 * 【第 2 步 · 分割】selectLargestRegionGrowingClusters —— 取最大的 N 个簇
 * ---------------------------------------------------------------------------
 * 做什么：
 *   把区域生长的结果按点数从大到小排序，取前 clusterCount 个（主流程传 2），
 *   各自还原成独立点云返回。
 *
 * 为什么取最大的两个：
 *   角焊缝 = 两块板。板面是画面里面积最大的两个面，
 *   其余的簇多半是边缘碎屑、反光噪点、夹具的一角，直接丢弃。
 *
 * 细节：
 *   · 用 stable_sort，点数相同时保持原有顺序（结果可复现）
 *   · 索引越界的点会被跳过，不会崩
 *   · 返回的点云保留了原彩色点云的 header 等信息
 * --------------------------------------------------------------------------- */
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

/* ---------------------------------------------------------------------------
 * 【第 3 步 · 拟合】fitPlaneParameters —— RANSAC 拟合单个平面
 * ---------------------------------------------------------------------------
 * 做什么：把一簇三维点，变成一条数学平面方程
 *              a*x + b*y + c*z + d = 0
 *         其中 (a,b,c) 是法向量，且被归一化成单位长度（关键，后面求交要用）。
 *
 * RANSAC 流程：
 *   重复 maxIterations 次（默认 1000）：
 *       ① 随机挑 3 个点 → 3 点唯一确定一个平面
 *       ② 数有多少点到这个平面的距离 < distanceThreshold（默认 1mm）
 *          这些点叫"内点"
 *       ③ 记住内点最多的那个平面
 *   最后用这批内点做一次整体精修（PCL 内部完成）
 *
 * 为什么不用普通最小二乘：
 *   点云里总有噪声点、反光点、边缘离群点。
 *   最小二乘会被这些坏点带偏，RANSAC 的策略是"多数点说了算"。
 *
 * 1mm 阈值是什么概念：
 *   钢板本身有加工误差，相机有测量误差，噪声已经在毫米级。
 *   阈值太小 → 内点不够，拟合失败
 *   阈值太大 → 会把隔壁面的点也吸进来
 *
 * 返回 false 的情况：
 *   · 点数不足 3
 *   · 内点不足 3 个
 *   · 法向量长度为 0（退化）
 * --------------------------------------------------------------------------- */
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

/* ---------------------------------------------------------------------------
 * 【第 4 步 · 求交】calculatePlaneIntersectionLine —— 两个平面求交线
 * ---------------------------------------------------------------------------
 * 数学原理（这步很短，但是整条流水线的核心）：
 *
 *   平面1:  n1 · p + d1 = 0      n1 = (a1,b1,c1)
 *   平面2:  n2 · p + d2 = 0      n2 = (a2,b2,c2)
 *
 *   交线方向 = n1 × n2   （叉积）
 *     直观理解：交线同时属于两个平面，所以它必须同时垂直于两个法向量，
 *     能满足"同时垂直于两个向量"的方向，只有它们的叉积。
 *
 *   交线上一点 = 用三个方程联立求解（两个平面 + 一个过原点的约束）
 *
 * 失败条件：
 *   |n1 × n2| ≈ 0  →  两个法向量平行  →  两个平面平行  →  没有交线
 *
 * 输出：
 *   intersectionLine.point     → 交线上任意一点
 *   intersectionLine.direction → 单位方向向量
 *
 * ⚠ 实际工程中最常见的失败原因不是"两块板真的平行"，
 *   而是第 3 步平面拟合歪了（把拐角当成了平面），
 *   导致两个平面近乎平行，交线跑到很远的地方或直接算不出来。
 * --------------------------------------------------------------------------- */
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

/* ---------------------------------------------------------------------------
 * 【第 3+4 步 组合】fitTwoPlanesAndCalculateIntersectionLine
 *                   —— 一次搞定：拟合两个平面 + 算交线
 * ---------------------------------------------------------------------------
 * 就是依次调用：
 *       fitPlaneParameters(第一个簇) → firstPlane
 *       fitPlaneParameters(第二个簇) → secondPlane
 *       calculatePlaneIntersectionLine(firstPlane, secondPlane) → 交线
 * 中间带打印，失败时给出具体是哪一步失败。
 * --------------------------------------------------------------------------- */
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

/* ---------------------------------------------------------------------------
 * 【第 5 步 · 投影】projectPointsNearIntersectionLine —— 筛选 + 正交投影
 * ---------------------------------------------------------------------------
 * 做什么：
 *   把"离交线足够近"的点，垂直压到交线上，得到一串落在同一条直线上的点。
 *
 * 每个点算三个量：
 *       offset  = P - 交线上一点
 *       axial   = offset · 单位方向          → 沿交线走到哪了
 *       radial  = offset - axial·单位方向     → 离交线的垂直距离
 *
 *       if (|radial|² > maxDistanceToLine²) 丢掉   // 太远，不是焊缝上的点
 *       否则 projected = 交线上一点 + axial·单位方向
 *
 * 为什么要投影：
 *   原始点散布在一条 V 形槽的两侧，直接找极值会受到"槽有多宽"的干扰。
 *   投影之后 radial 分量被抹掉，只剩"沿焊缝方向"这一个维度，
 *   端点才能算得干净。
 *
 * maxDistanceToLine = 5mm（主流程）的含义：
 *   只认距焊缝中心线 5mm 以内的点，再远的算噪声。
 *   调大 → 点更多更稳，但可能吸进板面孔洞的边缘
 *   调小 → 更纯净，但点太少可能凑不出两个端点
 *
 * 返回的两份点云：
 *   pointsBeforeProjection → 投影前的原始点（黄色显示，用来看筛选范围）
 *   projectedPoints        → 投影后的点   （洋红显示，都在一条线上）
 * --------------------------------------------------------------------------- */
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

/* ---------------------------------------------------------------------------
 * 【第 5 步 · 投影】findProjectionExtremePoints —— 找沿交线方向的两个端点
 * ---------------------------------------------------------------------------
 * 做什么：
 *   在投影点里，沿交线方向找"最靠前"和"最靠后"的两个点。
 *
 * 算法：
 *   对每个投影点计算它在一维坐标轴上的位置
 *       t = (P - 交线起点) · 单位方向
 *   取 t 最小的 → minimumPoint（通常是焊缝的起弧端）
 *   取 t 最大的 → maximumPoint（通常是焊缝的收弧端）
 *
 * 返回 false 的条件：
 *   · 有效点少于 2 个（凑不出"两个端点"）
 *   · 交线方向向量无效
 *
 * 这两个点就是算法认为的"焊缝实际起始和结束位置"。
 * --------------------------------------------------------------------------- */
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

/* ---------------------------------------------------------------------------
 * 【第 6 步 · 选择】findNearestProjectionExtremePoint —— 二选一，定焊接点
 * ---------------------------------------------------------------------------
 * 做什么：
 *   上一步算出了两个端点（起弧端 / 收弧端），本步根据"你期望的位置"
 *   挑出真正需要的那一个。
 *
 * 判断方法：纯距离比较
 *       d_min = |目标坐标 - 最小端点|
 *       d_max = |目标坐标 - 最大端点|
 *       谁小选谁
 *
 * 为什么需要这步：
 *   算法算出的端点和理论位置总有偏差（拍摄范围、噪声、参数影响），
 *   但它能保证"选的是这一侧对应的那个端点"，而不是随机挑一个。
 *   相当于用已知信息给不确定的结果加一道约束。
 *
 * 细节：距离完全相等时优先选 minimum（代码用 <=），
 *       极少数对称布局下这会影响结果。
 * --------------------------------------------------------------------------- */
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

/* ---------------------------------------------------------------------------
 * 【可视化】visualizePlaneCloudsAndIntersectionLine —— 一屏看清第 3~5 步
 * ---------------------------------------------------------------------------
 * 颜色约定：
 *   蓝色   → 最大簇（第一块板）
 *   绿色   → 第二大簇（第二块板）
 *   黄色   → 投影前的原始点
 *   洋红   → 投影到交线上的点
 *   红色线 → 两个平面的交线（焊缝）
 *
 * 这是调试时最有用的一个视图：如果红线没有正好落在两块板的夹角上，
 * 说明前面的变换或拟合出了问题。
 * --------------------------------------------------------------------------- */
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

/* ---------------------------------------------------------------------------
 * 【可视化】visualizePointCloudWithExtremeProjectedPoints —— 看两个端点
 * ---------------------------------------------------------------------------
 * 灰色点云 + 红球（最小端点）+ 蓝球（最大端点）。
 * 球的半径会随点云尺寸自适应（对角线长度的 0.5%），
 * 这样不管工件是大是小，标记都看得见。
 * --------------------------------------------------------------------------- */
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

/* ---------------------------------------------------------------------------
 * 【可视化】visualizePointCloudWithWeldPoint —— 最终结果确认
 * ---------------------------------------------------------------------------
 * 灰色点云 + 红色小球标记最终算出的焊接点。
 * main() 里就是用它把每一帧的结果显示给你看的。
 * --------------------------------------------------------------------------- */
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
/* ---------------------------------------------------------------------------
 * 【总调度】processWeldSpotPointCloudDirectory —— 把第 0~6 步串成流水线
 * ---------------------------------------------------------------------------
 * 这是整个程序的主干，一次处理一整个目录的多帧点云。
 *
 * 完整流程（对应文件开头的七步说明）：
 *
 *   ① transformPointCloudDirectoryToRobotBase()
 *        读 ROBOT.txt，逐帧把相机点云变换到基座系
 *
 *   ② 对每一帧循环：
 *        savePointCloud()                    先存一份变换后的点云，方便回看
 *        filterPointCloudByWeldSegments()    第 1 步：圆柱 ROI 裁剪（相当于是粗定位，确定好焊缝）
 *        segmentPointCloudByRegionGrowing()  第 2 步：法线区域生长分割
 *        selectLargestRegionGrowingClusters()第 2 步：取最大的两个簇
 *        fitTwoPlanesAndCalculateIntersectionLine()
 *                                            第 3+4 步：拟合两平面 + 求交线
 *        projectPointsNearIntersectionLine() 第 5 步：投影筛选
 *        findProjectionExtremePoints()       第 5 步：找两个端点
 *        findNearestProjectionExtremePoint() 第 6 步：选出焊接点
 *
 * 输入：
 *   pointPairs   焊缝线段端点对（基座系，单位 mm）。注意只用 front() 那一对。
 *   pointCloudDirectory    原始点云目录（含 ROBOT.txt）
 *   outputPointCloudDirectory  变换后点云的输出目录
 *   handEye      手眼矩阵
 * 输出：
 *   processingResults  每帧的完整中间结果（便于可视化 / 调试）
 *   返回值             每帧算出的焊接点坐标
 *
 * ⚠ 已知问题（当前代码存在，实际使用前建议修掉）：
 *   weldPoints 只有 2 个元素（来自 pointPairs.front()），
 *   而 weldPointIndex 每处理一帧就 +1。
 *   → 只要目录里超过 2 帧点云，第 3 帧就会抛
 *     "Weld endpoint index is out of range."
 *   正确做法应该是：按帧号去对应端点，或者所有帧都算同一个端点。
 * --------------------------------------------------------------------------- */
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

/* ---------------------------------------------------------------------------
 * 【入口】main —— 准备参数 + 调用流水线 + 展示结果
 * ---------------------------------------------------------------------------
 * 这里硬编码了三样东西，实际使用时需要改：
 *
 *   ① pointPairs : 期望的焊缝起止坐标（机器人基座系，单位 mm）
 *                   只有 front() 这一对被真正使用
 *
 *   ② pointCloudDirectory / outputPointCloudDirectory
 *                   输入点云目录、输出目录（当前指向 D:\project\...，需要改成实际路径）
 *
 *   ③ handEye     : 手眼矩阵（相机 → tool0），标定得到，单位 mm
 *                   前 3 列是旋转，第 4 列是平移，最后一行 0 0 0 1
 *
 * 执行完会：
 *   · 把每帧结果可视化（弹窗，关掉一个才出下一个）
 *   · 打印每帧算出的焊接点坐标
 *
 * 调试建议：把上面各函数里的 visualize* 注释逐个打开，
 *           能直观看到每一步的中间结果，比看日志快得多。
 * --------------------------------------------------------------------------- */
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