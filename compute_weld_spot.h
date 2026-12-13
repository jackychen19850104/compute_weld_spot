#pragma once

#include "axis8_cloud_transform.h"

#include <cstddef>
#include <pcl/PointIndices.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <string>
#include <utility>
#include <vector>

/**
 * @brief 将 PCL XYZ 点云保存为二进制 PCD 文件。
 * @param filePath 输出文件路径，相对路径基于程序工作目录。
 * @param pointCloud 待保存的点云。
 * @return 保存成功时返回 true，否则返回 false。
 */
bool savePointCloud(const std::string& filePath,
	const pcl::PointCloud<pcl::PointXYZ>& pointCloud);

/**
 * @brief 将 PCL XYZ 点云转换为 axis8 点云，坐标单位保持为毫米。
 * @param pointCloud 输入的 PCL 点云。
 * @return 保留点顺序及坐标值的 axis8 点云。
 */
axis8::PointCloud convertToAxis8PointCloud(
	const pcl::PointCloud<pcl::PointXYZ>& pointCloud);

/**
 * @brief 将 axis8 点云转换为 PCL XYZ 点云，坐标单位保持为毫米。
 * @param pointCloud 输入的 axis8 点云。
 * @return 保留点顺序及坐标值的 PCL 点云。
 */
pcl::PointCloud<pcl::PointXYZ> convertToPclPointCloud(
	const axis8::PointCloud& pointCloud);

/**
 * @brief 将指定机器人位姿下采集的相机点云变换到机器人基坐标系。
  * @param x_mm tool0 在机器人基坐标系中的 X 位置，单位 mm。
 * @param y_mm tool0 在机器人基坐标系中的 Y 位置，单位 mm。
 * @param z_mm tool0 在机器人基坐标系中的 Z 位置，单位 mm。
 * @param rx_deg 固定轴 RPY 的 Rx 角，单位度。
 * @param ry_deg 固定轴 RPY 的 Ry 角，单位度。
 * @param rz_deg 固定轴 RPY 的 Rz 角，单位度；旋转顺序为 Rz * Ry * Rx。
 * @param pointCloudPath 相机坐标系点云路径，支持 PCD 和 PLY；点坐标单位为 mm。
 * @param handEye 相机→tool0 手眼矩阵 T_tool0_camera，平移单位 mm。
 * @return 机器人基坐标系下的点云，单位 mm；保留输入点云结构和点顺序。
 * @throws std::runtime_error 位姿/手眼矩阵无效或点云文件加载失败。
 * @throws std::bad_alloc 内存不足。
 */
pcl::PointCloud<pcl::PointXYZ> transformPointCloudToRobotBase(
	double x_mm, double y_mm, double z_mm,
	double rx_deg, double ry_deg, double rz_deg,
	const std::string& pointCloudPath,
	const axis8::Matrix4d& handEye);

/** @brief 单帧点云变换结果；保存源文件名以便输出时分别命名。 */
struct TransformedCloudFile
{
	std::string sourceFileName;
	pcl::PointCloud<pcl::PointXYZ> pointCloud;
};

/**
  * @brief 按文件名自然排序读取目录中的点云，并按 ROBOT.txt 行序逐帧变换到机器人基坐标系。
 * @param directoryPath 包含 ROBOT.txt 和点云文件的目录；只扫描当前目录。
 * @param handEye 相机→tool0 手眼矩阵 T_tool0_camera，平移单位 mm。
 * @details 点云支持 PCD/PLY；忽略 *_base 输出文件。ROBOT.txt 每个有效行应为
 * x y z Rx Ry Rz 六个空白分隔数值，平移 mm、角度度；排序后的第 N 个点云对应第 N 行位姿。
 * 姿态使用 transformPointCloudToRobotBase2 的 Rx * Ry * Rz 旋转约定。
  * @return 按处理顺序返回每个源文件对应的独立基坐标系点云，不合并点云。
 * @throws std::runtime_error 目录、ROBOT.txt、点云文件、位姿数量或数据格式无效。
 * @throws std::bad_alloc 内存不足。
 */
std::vector<TransformedCloudFile> transformPointCloudDirectoryToRobotBase(
	const std::string& directoryPath,
	const axis8::Matrix4d& handEye);

/**
 * @brief 根据线段端点对生成延长后的有限圆柱，并筛选圆柱范围内的点云。
 * @param pointCloud 输入点云，坐标单位为毫米。
 * @param pointPairs 线段两端点组成的点对集合。
 * @param extensionDistance 每个端点沿线段方向向外延长的距离，单位毫米，默认 20 mm。
 * @param cylinderRadius 圆柱半径，单位毫米，默认 10 mm。
 * @return 筛选后的点云；多个点对对应的圆柱范围取并集，长度过小的线段会被忽略。
 */
pcl::PointCloud<pcl::PointXYZ> filterPointCloudByWeldSegments(
	const pcl::PointCloud<pcl::PointXYZ>& pointCloud,
	const std::vector<std::pair<pcl::PointXYZ, pcl::PointXYZ>>& pointPairs,
	double extensionDistance = 20.0,
	double cylinderRadius = 10.0);

/**
  * @brief 保存区域生长分割得到的簇索引和彩色点云。
 */
struct RegionGrowingResult
{
	std::vector<pcl::PointIndices> clusters;
	pcl::PointCloud<pcl::PointXYZRGB>::Ptr coloredCloud;
};

/**
 * @brief 使用法线区域生长对点云聚类并生成彩色聚类点云。
 * @param pointCloud 输入点云。
 * @param numberOfNeighbours 法线估计和区域扩展使用的邻域数，默认 30。
 * @param minClusterSize 最小簇点数，默认 50。
 * @param maxClusterSize 最大簇点数，默认 1,000,000。
 * @param smoothnessThresholdDegrees 法线平滑角度阈值，单位为度，默认 3 度。
 * @param curvatureThreshold 曲率阈值，默认 1.0。
  * @return 分割结果；簇索引对应输入点云中的点，输入为空时结果为空。
 */
RegionGrowingResult segmentPointCloudByRegionGrowing(
	const pcl::PointCloud<pcl::PointXYZ>& pointCloud,
	int numberOfNeighbours = 30,
	int minClusterSize = 100,
	int maxClusterSize = 1000000,
	float smoothnessThresholdDegrees = 3.0f,
	float curvatureThreshold = 1.0f);

/**
 * @brief 显示区域生长分割生成的彩色点云。
 * @param pointCloud 待显示的彩色点云。
 */
void visualizeColoredPointCloud(
	const pcl::PointCloud<pcl::PointXYZRGB>& pointCloud);

/**
 * @brief 从区域生长结果中提取点数最多的指定数量簇。
 * @param segmentationResult 区域生长分割结果。
 * @param clusterCount 要提取的最大簇数，默认 2。
  * @return 按簇大小降序排列的独立彩色点云列表；无有效结果时为空列表。
 */
std::vector<pcl::PointCloud<pcl::PointXYZRGB>> selectLargestRegionGrowingClusters(
	const RegionGrowingResult& segmentationResult,
	std::size_t clusterCount = 2);

/**
 * @brief 平面方程 a*x + b*y + c*z + d = 0 的归一化参数。
 */
struct PlaneParameters
{
	double a;
	double b;
	double c;
	double d;
};

/**
 * @brief 三维直线上的一点及其单位方向向量。
 */
struct LineParameters
{
	pcl::PointXYZ point;
	pcl::PointXYZ direction;
};

/**
 * @brief 使用 RANSAC 从点云拟合平面参数。
 * @param pointCloud 输入彩色点云。
 * @param planeParameters 输出的归一化平面参数。
 * @param distanceThreshold RANSAC 内点距离阈值，单位毫米，默认 1 mm。
 * @param maxIterations RANSAC 最大迭代次数，默认 1000。
 * @return 成功拟合平面时返回 true，否则返回 false。
 */
bool fitPlaneParameters(
	const pcl::PointCloud<pcl::PointXYZRGB>& pointCloud,
	PlaneParameters& planeParameters,
	double distanceThreshold = 1.0,
	int maxIterations = 1000);

/**
 * @brief 计算两个平面的交线。
 * @param firstPlane 第一个平面的参数。
 * @param secondPlane 第二个平面的参数。
 * @param intersectionLine 输出的交线上一点及单位方向向量。
 * @return 两平面存在唯一交线时返回 true；平行或近似平行时返回 false。
 */
bool calculatePlaneIntersectionLine(
	const PlaneParameters& firstPlane,
	const PlaneParameters& secondPlane,
	LineParameters& intersectionLine);

/**
 * @brief 分别拟合两个点云的平面，并计算两平面的交线。
 * @param firstPointCloud 第一个点云。
 * @param secondPointCloud 第二个点云。
 * @param firstPlane 输出的第一个平面参数。
 * @param secondPlane 输出的第二个平面参数。
 * @param intersectionLine 输出的交线参数。
 * @return 两个平面拟合成功且交线存在时返回 true，否则返回 false。
 */
bool fitTwoPlanesAndCalculateIntersectionLine(
	const pcl::PointCloud<pcl::PointXYZRGB>& firstPointCloud,
	const pcl::PointCloud<pcl::PointXYZRGB>& secondPointCloud,
	PlaneParameters& firstPlane,
	PlaneParameters& secondPlane,
	LineParameters& intersectionLine);

/**
 * @brief 保存交线投影前筛选出的点和投影后的点。
 */
struct IntersectionLineProjectionResult
{
	pcl::PointCloud<pcl::PointXYZRGB> pointsBeforeProjection;
	pcl::PointCloud<pcl::PointXYZRGB> projectedPoints;
};

/**
 * @brief 单个点云文件的焊缝处理结果及可视化所需数据。
 */
struct WeldSpotProcessingResult
{
	std::string sourceFileName;
	pcl::PointCloud<pcl::PointXYZ> filteredPointCloud;
	pcl::PointCloud<pcl::PointXYZRGB>::Ptr coloredCloud;
	std::vector<pcl::PointCloud<pcl::PointXYZRGB>> largestClusterClouds;
	IntersectionLineProjectionResult projectionResult;
	LineParameters intersectionLine;
	pcl::PointXYZ minimumProjectedPoint;
	pcl::PointXYZ maximumProjectedPoint;
	std::pair<pcl::PointXYZ, pcl::PointXYZ> nearestProjectedPoints;
};

/**
 * @brief 变换并处理目录中的点云，计算各有效帧对应的焊缝点。
 * @param pointPairs 焊缝线段端点对。
 * @param pointCloudDirectory 包含待处理点云和机器人位姿数据的目录。
 * @param outputPointCloudDirectory 变换后点云的输出目录。
 * @param handEye 相机到 tool0 的手眼矩阵。
 * @param processingResults 输出每帧处理结果，供调用端在处理函数外使用。
 * @return 按处理顺序返回每个有效帧对应的最近投影焊缝点。
 * @throws std::runtime_error 输入、点云处理、输出失败或焊缝端点索引超出范围时抛出。
 */
std::vector<pcl::PointXYZ> processWeldSpotPointCloudDirectory(
	const std::vector<std::pair<pcl::PointXYZ, pcl::PointXYZ>>& pointPairs,
	const std::string& pointCloudDirectory,
	const std::string& outputPointCloudDirectory,
	const axis8::Matrix4d& handEye,
	std::vector<WeldSpotProcessingResult>& processingResults);

/**
 * @brief 筛选距交线不超过阈值的点，并将其正交投影到无限交线上。
 * @param pointCloud 待处理的彩色点云。
 * @param intersectionLine 交线上一点及其单位方向向量。
 * @param maxDistanceToLine 点到交线的最大垂直距离，单位毫米，默认 5 mm。
  * @return 包含投影前筛选点和投影后点的结果；无符合点或参数无效时结果为空。
 */
IntersectionLineProjectionResult projectPointsNearIntersectionLine(
	const pcl::PointCloud<pcl::PointXYZRGB>& pointCloud,
	const LineParameters& intersectionLine,
	double maxDistanceToLine = 5.0);

/**
 * @brief 查找投影点云沿交线方向最外侧的两个点。
 * @param projectedPoints 投影到交线上的点云。
 * @param intersectionLine 交线上一点及其方向向量。
 * @param minimumPoint 输出沿交线方向最小位置的点。
 * @param maximumPoint 输出沿交线方向最大位置的点。
 * @return 找到至少两个有效点且交线方向有效时返回 true，否则返回 false。
 */
bool findProjectionExtremePoints(
	const pcl::PointCloud<pcl::PointXYZRGB>& projectedPoints,
	const LineParameters& intersectionLine,
	pcl::PointXYZ& minimumPoint,
	pcl::PointXYZ& maximumPoint);

/**
 * @brief 返回距离当前焊缝坐标最近的投影极值点。
 * @param pointPairsCoordinate 当前焊缝端点坐标。
 * @param minimumProjectedPoint 沿交线方向最小位置的投影点。
 * @param maximumProjectedPoint 沿交线方向最大位置的投影点。
 * @param nearestProjectedPoint 输出距离最近的投影点；距离相等时选择 minimumProjectedPoint。
 * @return 输入坐标有效时返回 true，否则返回 false。
 */
bool findNearestProjectionExtremePoint(
	const pcl::PointXYZ& pointPairsCoordinate,
	const pcl::PointXYZ& minimumProjectedPoint,
	const pcl::PointXYZ& maximumProjectedPoint,
	pcl::PointXYZ& nearestProjectedPoint);

/**
 * @brief 在同一窗口中显示点云及沿交线方向最外侧的两个投影点。
 * @param pointCloud 待显示的点云。
 * @param minimumProjectedPoint 沿交线方向最小位置的投影点。
 * @param maximumProjectedPoint 沿交线方向最大位置的投影点。
 */
void visualizePointCloudWithExtremeProjectedPoints(
	const pcl::PointCloud<pcl::PointXYZ>& pointCloud,
	const pcl::PointXYZ& minimumProjectedPoint,
	const pcl::PointXYZ& maximumProjectedPoint);

/**
 * @brief 在同一窗口中显示点云和最近投影焊缝点。
 * @param pointCloud 待显示的点云。
 * @param weldPoint 待显示的最近投影焊缝点。
 */
void visualizePointCloudWithWeldPoint(
	const pcl::PointCloud<pcl::PointXYZ>& pointCloud,
	const pcl::PointXYZ& weldPoint);

/**
  * @brief 在同一窗口中用不同颜色显示两个簇、投影前后点和交线。
 * @param firstPointCloud 最大簇点云。
 * @param secondPointCloud 第二大簇点云。
 * @param pointsBeforeProjection 距交线阈值内的原始点。
 * @param projectedPoints 投影到交线上的点。
 * @param intersectionLine 两平面的交线参数。
 */
void visualizeClustersProjectionAndIntersectionLine(
	const pcl::PointCloud<pcl::PointXYZRGB>& firstPointCloud,
	const pcl::PointCloud<pcl::PointXYZRGB>& secondPointCloud,
	const pcl::PointCloud<pcl::PointXYZRGB>& pointsBeforeProjection,
	const pcl::PointCloud<pcl::PointXYZRGB>& projectedPoints,
	const LineParameters& intersectionLine);
