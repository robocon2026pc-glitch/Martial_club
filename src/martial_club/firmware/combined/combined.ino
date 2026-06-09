// ═══════════════════════════════════════════════════════════════════════════════
//  UNIFIED micro-ROS FIRMWARE
//  ───────────────────────────────────────────────────────────────────────────────
//  Drive            : LEDC PWM + watchdog + RCCHECK   (from Document 1 — kept)
//  Spear arm        : interface, servo sweep, stepper handling, ACKs, relay
//                     ── RETAINED VERBATIM from the tested Document 1 ──
//  Proximity sensor : poll + publish-on-change        (from Document 1 — kept)
//  KFS arm          : 2 steppers + main/gripper/flapper servos (from Document 2)
//  joint_states     : full 6-joint feedback           (from Document 2)
//
//  Bug fixed during merge: kfs_callback now guards `data.size < 5` (Doc 2 used <4,
//  which read data.data[4] out of bounds when exactly 4 elements arrived).
//
//  ── ROS INTERFACE ──────────────────────────────────────────────────────────────
//  SUBSCRIBES:
//    /cmd_vel          geometry_msgs/Twist
//    arm_command       std_msgs/Float32MultiArray  [value, relay, mode]   (spear)
//    /kfs_arm_cmd      std_msgs/Float64MultiArray  [j1, j2, servo, grip, flap]
//  PUBLISHES:
//    arm_status        std_msgs/UInt8              (spear ACK)
//    proximity_sensor  std_msgs/Bool              (true = object detected)
//    /joint_states     sensor_msgs/JointState
// ═══════════════════════════════════════════════════════════════════════════════

#include <micro_ros_arduino.h>
#include <AccelStepper.h>
#include <Wire.h>
#include <Adafruit_PWMServoDriver.h>
#include <math.h>
#include <rcl/rcl.h>
#include <rcl/error_handling.h>
#include <rclc/rclc.h>
#include <rclc/executor.h>
#include <geometry_msgs/msg/twist.h>
#include <std_msgs/msg/float32_multi_array.h>
#include <std_msgs/msg/float64_multi_array.h>   // ── KFS arm
#include <std_msgs/msg/u_int8.h>
#include <std_msgs/msg/bool.h>
#include <sensor_msgs/msg/joint_state.h>        // ── joint feedback

// ── Drive pins ───────────────────────────────────────────────────────────────
#define LEFT_PWM_PIN   25
#define LEFT_DIR_PIN   16
#define RIGHT_PWM_PIN  26
#define RIGHT_DIR_PIN  17
#define LED_BUILTIN    2

// ── Spear arm pins (Doc 1) ─────────────────────────────────────────────────────
#define STEP_PIN       33
#define DIR_PIN        13
#define RELAY_PIN      14

// ── KFS arm stepper pins (Doc 2) ───────────────────────────────────────────────
#define KFS1_STEP_PIN  32
#define KFS1_DIR_PIN   19
#define KFS2_STEP_PIN  27
#define KFS2_DIR_PIN   18

// ── Proximity sensor ─────────────────────────────────────────────────────────
#define SENSOR_PIN     34                 // LOW = object detected
#define SENSOR_POLL_MS 100

// ── PCA9685 servo driver ──────────────────────────────────────────────────────
#define SERVO_FREQ        50
#define SERVO_PULSE_MIN   102             // ~0.5 ms @ 50 Hz
#define SERVO_PULSE_MAX   512             // ~2.5 ms @ 50 Hz
#define SPEAR_SERVO_CH    3               // spear servo channel
#define KFS_MAIN_CH       0
#define KFS_L_CH          1
#define KFS_R_CH          2
#define KFS_FL_CH         4
#define KFS_FR_CH         5

// ── LEDC PWM config (ESP32 core 3.x) ──────────────────────────────────────────
#define PWM_FREQ       20000
#define PWM_RESOLUTION 8

// ── Drive geometry (Doc 1) ─────────────────────────────────────────────────────
#define LEFT_MOTOR_DIR   (-1)
#define RIGHT_MOTOR_DIR  (+1)
#define TRACK_WIDTH      0.775f
#define MAX_WHEEL_VEL    1.170f
#define MIN_PWM_LINEAR   40
#define MAX_PWM_LINEAR   100
#define MIN_PWM_TURN     80
#define MAX_PWM_TURN     130
#define CMD_TIMEOUT_MS   2000

// ── Spear arm constants (Doc 1) ────────────────────────────────────────────────
#define STEPS_PER_MM     6.25f
#define SPEAR_SERVO_MIN  76               // spear servo ANGLE limits (was SERVO_MIN)
#define SPEAR_SERVO_MAX  143
#define SERVO_SETTLE_MS  500
#define SERVO_STEP_MS    15               // ms between each 1-degree step

// ── Spear arm command modes (data[2]) ──────────────────────────────────────────
#define MODE_SERVO       0
#define MODE_STEPPER     1
#define MODE_RELAY       2

// ── Spear arm status values published on arm_status ────────────────────────────
#define STATUS_IDLE          0
#define STATUS_SERVO_DONE    1
#define STATUS_STEPPER_DONE  2
#define STATUS_RELAY_DONE    3

// ── KFS arm constants (Doc 2) ──────────────────────────────────────────────────
#define STEPS_PER_REV_17   200
#define MICROSTEPPING_17   8
#define GEAR_RATIO_17      25
#define TOTAL_STEPS_17     (STEPS_PER_REV_17 * MICROSTEPPING_17 * GEAR_RATIO_17)

#define STEPS_PER_REV_23   200
#define MICROSTEPPING_23   8
#define GEAR_RATIO_23      24
#define TOTAL_STEPS_23     (STEPS_PER_REV_23 * MICROSTEPPING_23 * GEAR_RATIO_23)

#define NUM_JOINTS         6

// ── Error check macros (Doc 1) ─────────────────────────────────────────────────
#define RCCHECK(fn)     { rcl_ret_t rc = fn; if (rc != RCL_RET_OK) { error_loop(); } }
#define RCSOFTCHECK(fn) { rcl_ret_t rc = fn; if (rc != RCL_RET_OK) {} }

// ═════════════════════════════════════════════════════════════════════════════
//  Hardware objects
// ═════════════════════════════════════════════════════════════════════════════
AccelStepper             stepper(AccelStepper::DRIVER, STEP_PIN, DIR_PIN);          // spear (Doc 1)
AccelStepper             kfsJoint1(AccelStepper::DRIVER, KFS1_STEP_PIN, KFS1_DIR_PIN);
AccelStepper             kfsJoint2(AccelStepper::DRIVER, KFS2_STEP_PIN, KFS2_DIR_PIN);
Adafruit_PWMServoDriver  pwm = Adafruit_PWMServoDriver();
rcl_clock_t              ros_clock;

void setServoAngle(uint8_t channel, int angle) {
    angle = constrain(angle, 0, 180);
    int pulse = map(angle, 0, 180, SERVO_PULSE_MIN, SERVO_PULSE_MAX);
    pwm.setPWM(channel, 0, pulse);
}

// ═════════════════════════════════════════════════════════════════════════════
//  micro-ROS objects
// ═════════════════════════════════════════════════════════════════════════════
rcl_subscription_t            cmd_vel_sub;
rcl_subscription_t            arm_sub;       // spear (Doc 1)
rcl_subscription_t            kfs_sub;       // KFS  (Doc 2)
rcl_publisher_t               arm_status_pub;
rcl_publisher_t               proximity_pub;
rcl_publisher_t               joint_pub;     // joint_states

geometry_msgs__msg__Twist         cmd_vel_msg;
std_msgs__msg__Float32MultiArray  arm_msg;
std_msgs__msg__Float64MultiArray  kfs_msg;
std_msgs__msg__UInt8              arm_status_msg;
std_msgs__msg__Bool               proximity_msg;
sensor_msgs__msg__JointState      joint_msg;

float  arm_msg_data[4];                            // spear command buffer (capacity 4)
double kfs_buffer[5];                              // KFS  command buffer (capacity 5)

rclc_executor_t  executor;
rclc_support_t   support;
rcl_allocator_t  allocator;
rcl_node_t       node;

// ── joint_states storage ───────────────────────────────────────────────────────
const char * joint_names[NUM_JOINTS] = {
    "spear_linear_joint", "spear_servo_joint",
    "kfs_joint1",         "kfs_joint2",
    "kfs_servo_joint",    "gripper_joint"
};
rosidl_runtime_c__String joint_name_array[NUM_JOINTS];
double joint_positions[NUM_JOINTS];
double joint_velocities[NUM_JOINTS];
double joint_efforts[NUM_JOINTS];

// ═════════════════════════════════════════════════════════════════════════════
//  Drive state (Doc 1)
// ═════════════════════════════════════════════════════════════════════════════
unsigned long last_cmd_ms    = 0;
bool          motors_stopped = true;

// ═════════════════════════════════════════════════════════════════════════════
//  Spear arm state (Doc 1 — RETAINED VERBATIM)
// ═════════════════════════════════════════════════════════════════════════════
volatile bool  arm_new_cmd       = false;
volatile float pending_value     = 0.0f;
volatile int   pending_mode      = -1;

long           target_steps      = 0;    // persistent absolute step position

bool           motor_enabled     = false;
unsigned long  stop_time         = 0;
bool           motion_in_prog    = false;

bool           servo_settling      = false;
unsigned long  servo_cmd_time      = 0;
int            servo_pos           = 76; // current physical spear servo position
int            servo_target        = 76; // commanded target
unsigned long  servo_last_step_ms  = 0;

// ═════════════════════════════════════════════════════════════════════════════
//  Proximity sensor state (Doc 1)
// ═════════════════════════════════════════════════════════════════════════════
bool           last_sensor_state = false;
unsigned long  last_sensor_poll  = 0;

// ═════════════════════════════════════════════════════════════════════════════
//  KFS arm state (Doc 2)
// ═════════════════════════════════════════════════════════════════════════════
volatile bool  newKfsCmd     = false;
float          kfsJoint1Deg  = 0.0f;
float          kfsJoint2Deg  = 0.0f;
float          kfsServoDeg   = 105.0f;
int            gripperState  = 0;
int            flapperState  = 0;
unsigned long  last_joint_pub = 0;

// ── angle <-> step helpers (Doc 2) ──────────────────────────────────────────────
long  angleToSteps17(float angle) { return (long)((angle / 360.0f) * TOTAL_STEPS_17); }
float stepsToAngle17(long steps)  { return (steps * 360.0f) / TOTAL_STEPS_17; }
long  angleToSteps23(float angle) { return (long)((angle / 360.0f) * TOTAL_STEPS_23); }
float stepsToAngle23(long steps)  { return (steps * 360.0f) / TOTAL_STEPS_23; }

// ═════════════════════════════════════════════════════════════════════════════
//  LEDC compatibility shim — works on ESP32 Arduino core 2.x AND 3.x
//    Core 3.x : pin-based   ledcAttach(pin, ...)   / ledcWrite(pin, duty)
//    Core 2.x : channel-based ledcSetup + ledcAttachPin / ledcWrite(ch, duty)
//  The two drive PWM pins map to LEDC channels 0 and 1 on core 2.x.
//  (PCA9685 servos are I2C, so there is no LEDC channel conflict.)
// ═════════════════════════════════════════════════════════════════════════════
#if ESP_ARDUINO_VERSION_MAJOR < 3
static inline uint8_t pwm_chan(uint8_t pin) { return (pin == LEFT_PWM_PIN) ? 0 : 1; }
#endif

static inline void pwm_setup(uint8_t pin) {
#if ESP_ARDUINO_VERSION_MAJOR >= 3
    ledcAttach(pin, PWM_FREQ, PWM_RESOLUTION);
#else
    uint8_t ch = pwm_chan(pin);
    ledcSetup(ch, PWM_FREQ, PWM_RESOLUTION);
    ledcAttachPin(pin, ch);
#endif
}

static inline void pwm_write(uint8_t pin, uint8_t duty) {
#if ESP_ARDUINO_VERSION_MAJOR >= 3
    ledcWrite(pin, duty);
#else
    ledcWrite(pwm_chan(pin), duty);
#endif
}

// ═════════════════════════════════════════════════════════════════════════════
//  Drive helpers (Doc 1)
// ═════════════════════════════════════════════════════════════════════════════
void set_motor(uint8_t pwm_pin, uint8_t dir_pin, int motor_dir, float velocity) {
    velocity = constrain(velocity * motor_dir, -1.0f, 1.0f);
    uint8_t duty = (uint8_t)(fabs(velocity) * 255.0f);
    digitalWrite(dir_pin, velocity >= 0.0f ? LOW : HIGH);
    pwm_write(pwm_pin, duty);
}

void stop_motors() {
    pwm_write(LEFT_PWM_PIN,  0);
    pwm_write(RIGHT_PWM_PIN, 0);
    digitalWrite(LEFT_DIR_PIN,  LOW);
    digitalWrite(RIGHT_DIR_PIN, LOW);
    motors_stopped = true;
}

// ═════════════════════════════════════════════════════════════════════════════
//  cmd_vel callback (Doc 1)
// ═════════════════════════════════════════════════════════════════════════════
void cmd_vel_callback(const void * msgin) {
    const geometry_msgs__msg__Twist * msg =
        (const geometry_msgs__msg__Twist *)msgin;

    last_cmd_ms    = millis();
    motors_stopped = false;

    float linear  = -(float)msg->linear.x;   // negate: physical wiring gives reversed linear
    float angular =  (float)msg->angular.z;

    const float max_lin = (MAX_PWM_LINEAR / 255.0f) * MAX_WHEEL_VEL;
    const float min_lin = (MIN_PWM_LINEAR / 255.0f) * MAX_WHEEL_VEL;
    const float max_ang = (MAX_PWM_TURN   / 255.0f) * MAX_WHEEL_VEL / (TRACK_WIDTH / 2.0f);
    const float min_ang = (MIN_PWM_TURN   / 255.0f) * MAX_WHEEL_VEL / (TRACK_WIDTH / 2.0f);

    if (fabs(linear) > 0.001f)
        linear = constrain(fabs(linear), min_lin, max_lin) * (linear >= 0.0f ? 1.0f : -1.0f);

    if (fabs(angular) > 0.001f) {
        float ang_min = (fabs(linear) < 0.01f) ? min_ang : 0.0f;
        angular = constrain(fabs(angular), ang_min, max_ang) * (angular >= 0.0f ? 1.0f : -1.0f);
    }

    float v_left  = (linear - angular * (TRACK_WIDTH / 2.0f)) / MAX_WHEEL_VEL;
    float v_right = (linear + angular * (TRACK_WIDTH / 2.0f)) / MAX_WHEEL_VEL;

    float max_v = max(fabs(v_left), fabs(v_right));
    if (max_v > 1.0f) { v_left /= max_v; v_right /= max_v; }

    // Left/right outputs are physically interchanged → swap the wheel velocities.
    // (*_MOTOR_DIR stay with their own pins; they fix per-motor wiring polarity.)
    set_motor(LEFT_PWM_PIN,  LEFT_DIR_PIN,  LEFT_MOTOR_DIR,  v_right);
    set_motor(RIGHT_PWM_PIN, RIGHT_DIR_PIN, RIGHT_MOTOR_DIR, v_left);
}

// ═════════════════════════════════════════════════════════════════════════════
//  arm_callback — SPEAR ARM (Doc 1 — RETAINED VERBATIM)
//  Relay → handled + ACK'd immediately. Servo / stepper → posted to flags.
// ═════════════════════════════════════════════════════════════════════════════
void arm_callback(const void * msgin) {
    const std_msgs__msg__Float32MultiArray * m =
        (const std_msgs__msg__Float32MultiArray *)msgin;

    if (m->data.size < 3) return;   // malformed — ignore

    int mode = (int)m->data.data[2];

    if (mode == MODE_RELAY) {
        bool relay_on = (m->data.data[1] > 0.5f);
        digitalWrite(RELAY_PIN, relay_on ? HIGH : LOW);
        arm_status_msg.data = STATUS_RELAY_DONE;
        RCSOFTCHECK(rcl_publish(&arm_status_pub, &arm_status_msg, NULL));
        return;
    }

    // Only accept a new stepper command when not mid-motion
    if (mode == MODE_STEPPER && motion_in_prog) return;

    pending_value = m->data.data[0];
    pending_mode  = mode;
    arm_new_cmd   = true;
}

// ═════════════════════════════════════════════════════════════════════════════
//  kfs_callback — KFS ARM (Doc 2)
//  FIX: guard `data.size < 5` (Doc 2 used <4 → out-of-bounds read on data[4]).
// ═════════════════════════════════════════════════════════════════════════════
void kfs_callback(const void * msgin) {
    const std_msgs__msg__Float64MultiArray * m =
        (const std_msgs__msg__Float64MultiArray *)msgin;

    if (m->data.size < 5) return;   // need [j1, j2, servo, grip, flap]

    kfsJoint1Deg = (float)m->data.data[0];
    kfsJoint2Deg = (float)m->data.data[1];
    kfsServoDeg  = (float)m->data.data[2];
    gripperState = (int)m->data.data[3];
    flapperState = (int)m->data.data[4];
    newKfsCmd    = true;
}

// ═════════════════════════════════════════════════════════════════════════════
//  publish_status (Doc 1)
// ═════════════════════════════════════════════════════════════════════════════
void publish_status(uint8_t status) {
    arm_status_msg.data = status;
    RCSOFTCHECK(rcl_publish(&arm_status_pub, &arm_status_msg, NULL));
}

// ═════════════════════════════════════════════════════════════════════════════
//  publishJointStates (Doc 2 — spear joints wired to Doc 1 variables)
// ═════════════════════════════════════════════════════════════════════════════
void publishJointStates() {
    rcl_time_point_value_t now;
    RCSOFTCHECK(rcl_clock_get_now(&ros_clock, &now));
    joint_msg.header.stamp.sec     = now / 1000000000ULL;
    joint_msg.header.stamp.nanosec = now % 1000000000ULL;

    // [0] spear linear joint (metres) — uses Doc 1 'stepper' + STEPS_PER_MM
    double spear_mm = (double)stepper.currentPosition() / STEPS_PER_MM;
    joint_msg.position.data[0] = spear_mm / 1000.0;
    joint_msg.velocity.data[0] = ((double)stepper.speed() / STEPS_PER_MM) / 1000.0;
    joint_msg.effort.data[0]   = 0.0;

    // [1] spear servo joint (rad) — uses Doc 1 'servo_pos'
    joint_msg.position.data[1] = servo_pos * M_PI / 180.0;
    joint_msg.velocity.data[1] = 0.0;
    joint_msg.effort.data[1]   = 0.0;

    // [2] kfs joint1
    joint_msg.position.data[2] = stepsToAngle23(kfsJoint1.currentPosition()) * M_PI / 180.0;
    joint_msg.velocity.data[2] = ((kfsJoint1.speed() * 360.0) / TOTAL_STEPS_23) * M_PI / 180.0;
    joint_msg.effort.data[2]   = 0.0;

    // [3] kfs joint2
    joint_msg.position.data[3] = stepsToAngle17(kfsJoint2.currentPosition()) * M_PI / 180.0;
    joint_msg.velocity.data[3] = ((kfsJoint2.speed() * 360.0) / TOTAL_STEPS_17) * M_PI / 180.0;
    joint_msg.effort.data[3]   = 0.0;

    // [4] kfs servo joint
    joint_msg.position.data[4] = (kfsServoDeg - 105.0) * M_PI / 180.0;
    joint_msg.velocity.data[4] = 0.0;
    joint_msg.effort.data[4]   = 0.0;

    // [5] gripper joint
    joint_msg.position.data[5] = (gripperState == 1) ? 0.35 : 0.0;
    joint_msg.velocity.data[5] = 0.0;
    joint_msg.effort.data[5]   = 0.0;

    RCSOFTCHECK(rcl_publish(&joint_pub, &joint_msg, NULL));
}

// ═════════════════════════════════════════════════════════════════════════════
//  error_loop — blinks LED, never returns (Doc 1)
// ═════════════════════════════════════════════════════════════════════════════
void error_loop() {
    stop_motors();
    while (true) {
        digitalWrite(LED_BUILTIN, !digitalRead(LED_BUILTIN));
        delay(100);
    }
}

// ═════════════════════════════════════════════════════════════════════════════
//  setup
// ═════════════════════════════════════════════════════════════════════════════
void setup() {
    // ── Drive pins ──────────────────────────────────────────────────────────
    pinMode(LEFT_PWM_PIN,  OUTPUT);
    pinMode(RIGHT_PWM_PIN, OUTPUT);
    pinMode(LEFT_DIR_PIN,  OUTPUT);
    pinMode(RIGHT_DIR_PIN, OUTPUT);
    pinMode(LED_BUILTIN,   OUTPUT);

    // Hold Cytron inputs neutral before LEDC takes over
    digitalWrite(LEFT_PWM_PIN,  LOW);
    digitalWrite(RIGHT_PWM_PIN, LOW);
    digitalWrite(LEFT_DIR_PIN,  LOW);
    digitalWrite(RIGHT_DIR_PIN, LOW);
    delay(300);

    pwm_setup(LEFT_PWM_PIN);
    pwm_setup(RIGHT_PWM_PIN);
    stop_motors();

    // ── Spear arm pins / stepper (Doc 1) ──────────────────────────────────────
    pinMode(RELAY_PIN, OUTPUT);
    digitalWrite(RELAY_PIN, LOW);   // gripper open on boot

    stepper.setMaxSpeed(1500);
    stepper.setAcceleration(500);
    stepper.setCurrentPosition(0);
    target_steps = 0;

    // ── KFS arm steppers (Doc 2) ──────────────────────────────────────────────
    kfsJoint1.setMaxSpeed(3500);
    kfsJoint1.setAcceleration(2500);
    kfsJoint1.setCurrentPosition(0);
    kfsJoint2.setMaxSpeed(3500);
    kfsJoint2.setAcceleration(2500);
    kfsJoint2.setCurrentPosition(0);

    // ── PCA9685 servos ────────────────────────────────────────────────────────
    Wire.begin();
    pwm.begin();
    pwm.setPWMFreq(SERVO_FREQ);
    delay(10);
    setServoAngle(SPEAR_SERVO_CH, servo_pos);        // spear servo @ 76 (Doc 1)
    setServoAngle(KFS_MAIN_CH, (int)kfsServoDeg);    // KFS defaults (Doc 2)
    setServoAngle(KFS_L_CH, 90);
    setServoAngle(KFS_R_CH, 90);
    setServoAngle(KFS_FL_CH, 120);
    setServoAngle(KFS_FR_CH, 70);

    // ── Proximity sensor (Doc 1) ──────────────────────────────────────────────
    pinMode(SENSOR_PIN, INPUT);
    last_sensor_state = (digitalRead(SENSOR_PIN) == LOW);

    // ── micro-ROS transport ───────────────────────────────────────────────────
    set_microros_transports();
    delay(2000);

    allocator = rcl_get_default_allocator();
    RCCHECK(rclc_support_init(&support, 0, NULL, &allocator));
    RCCHECK(rclc_node_init_default(&node, "robot_controller_node", "", &support));

    // ── cmd_vel subscriber ────────────────────────────────────────────────────
    RCCHECK(rclc_subscription_init_default(
        &cmd_vel_sub, &node,
        ROSIDL_GET_MSG_TYPE_SUPPORT(geometry_msgs, msg, Twist),
        "/cmd_vel"));

    // ── arm_command subscriber (spear, Doc 1) ─────────────────────────────────
    arm_msg.data.data     = arm_msg_data;
    arm_msg.data.size     = 0;
    arm_msg.data.capacity = 4;
    RCCHECK(rclc_subscription_init_default(
        &arm_sub, &node,
        ROSIDL_GET_MSG_TYPE_SUPPORT(std_msgs, msg, Float32MultiArray),
        "arm_command"));

    // ── kfs_arm_cmd subscriber (KFS, Doc 2) ────────────────────────────────────
    kfs_msg.data.data     = kfs_buffer;
    kfs_msg.data.size     = 0;
    kfs_msg.data.capacity = 5;
    RCCHECK(rclc_subscription_init_default(
        &kfs_sub, &node,
        ROSIDL_GET_MSG_TYPE_SUPPORT(std_msgs, msg, Float64MultiArray),
        "/kfs_arm_cmd"));

    // ── arm_status publisher (Doc 1) ───────────────────────────────────────────
    RCCHECK(rclc_publisher_init_default(
        &arm_status_pub, &node,
        ROSIDL_GET_MSG_TYPE_SUPPORT(std_msgs, msg, UInt8),
        "arm_status"));

    // ── proximity_sensor publisher (Doc 1) ─────────────────────────────────────
    RCCHECK(rclc_publisher_init_default(
        &proximity_pub, &node,
        ROSIDL_GET_MSG_TYPE_SUPPORT(std_msgs, msg, Bool),
        "proximity_sensor"));

    // ── joint_states publisher (Doc 2) ─────────────────────────────────────────
    RCCHECK(rclc_publisher_init_default(
        &joint_pub, &node,
        ROSIDL_GET_MSG_TYPE_SUPPORT(sensor_msgs, msg, JointState),
        "/joint_states"));

    // ── Clock for joint_states header (Doc 2) ──────────────────────────────────
    RCCHECK(rcl_clock_init(RCL_SYSTEM_TIME, &ros_clock, &allocator));

    // ── joint_msg buffers (Doc 2) ───────────────────────────────────────────────
    joint_msg.name.data     = joint_name_array;
    joint_msg.name.size     = NUM_JOINTS;
    joint_msg.name.capacity = NUM_JOINTS;
    for (int i = 0; i < NUM_JOINTS; i++) {
        joint_msg.name.data[i].data     = (char *)joint_names[i];
        joint_msg.name.data[i].size     = strlen(joint_names[i]);
        joint_msg.name.data[i].capacity = strlen(joint_names[i]) + 1;
    }
    joint_msg.position.data = joint_positions;
    joint_msg.position.size = NUM_JOINTS;
    joint_msg.position.capacity = NUM_JOINTS;
    joint_msg.velocity.data = joint_velocities;
    joint_msg.velocity.size = NUM_JOINTS;
    joint_msg.velocity.capacity = NUM_JOINTS;
    joint_msg.effort.data = joint_efforts;
    joint_msg.effort.size = NUM_JOINTS;
    joint_msg.effort.capacity = NUM_JOINTS;

    // ── Executor — 3 subscriptions (publishers need no executor entry) ─────────
    RCCHECK(rclc_executor_init(&executor, &support.context, 3, &allocator));
    RCCHECK(rclc_executor_add_subscription(
        &executor, &cmd_vel_sub, &cmd_vel_msg, &cmd_vel_callback, ON_NEW_DATA));
    RCCHECK(rclc_executor_add_subscription(
        &executor, &arm_sub, &arm_msg, &arm_callback, ON_NEW_DATA));
    RCCHECK(rclc_executor_add_subscription(
        &executor, &kfs_sub, &kfs_msg, &kfs_callback, ON_NEW_DATA));

    digitalWrite(LED_BUILTIN, HIGH);   // solid = node running
}

// ═════════════════════════════════════════════════════════════════════════════
//  loop
// ═════════════════════════════════════════════════════════════════════════════
void loop() {
    // ① Non-blocking spin (0 ns timeout) — never delays stepper.run()
    RCSOFTCHECK(rclc_executor_spin_some(&executor, RCL_MS_TO_NS(0)));

    // ② Process new SPEAR arm command (Doc 1)
    if (arm_new_cmd) {
        arm_new_cmd = false;

        if (pending_mode == MODE_SERVO) {
            servo_target   = constrain((int)pending_value, SPEAR_SERVO_MIN, SPEAR_SERVO_MAX);
            servo_settling = true;
            // ACK after sweep reaches target + SERVO_SETTLE_MS (block ⑥)

        } else if (pending_mode == MODE_STEPPER) {
            target_steps += (long)(pending_value * STEPS_PER_MM);
            stepper.enableOutputs();
            stepper.moveTo(target_steps);
            motor_enabled  = true;
            motion_in_prog = true;
            stop_time      = 0;
            // ACK after distanceToGo==0 + 1 s hold-off (block ⑤)
        }
    }

    // ③ Process new KFS arm command (Doc 2)
    if (newKfsCmd) {
        newKfsCmd = false;
        kfsJoint1.moveTo(angleToSteps23(kfsJoint1Deg));
        kfsJoint2.moveTo(angleToSteps17(kfsJoint2Deg));
        setServoAngle(KFS_MAIN_CH, (int)kfsServoDeg);

        if (gripperState == 1) { setServoAngle(KFS_L_CH, 110); setServoAngle(KFS_R_CH, 70); }
        else                   { setServoAngle(KFS_L_CH, 90);  setServoAngle(KFS_R_CH, 90); }

        if (flapperState == 1) { setServoAngle(KFS_FL_CH, 179); setServoAngle(KFS_FR_CH, 13); }
        else                   { setServoAngle(KFS_FL_CH, 120); setServoAngle(KFS_FR_CH, 70); }
    }

    // ④ Stepper pulse generation — must run every iteration
    stepper.run();      // spear
    kfsJoint1.run();    // KFS
    kfsJoint2.run();    // KFS

    // ⑤ Spear stepper completion: distanceToGo==0 → 1 s hold-off → STEPPER_DONE
    if (motor_enabled) {
        if (stepper.distanceToGo() == 0) {
            if (stop_time == 0) stop_time = millis();
            if (millis() - stop_time > 1000) {
                stepper.disableOutputs();
                motor_enabled  = false;
                motion_in_prog = false;
                stop_time      = 0;
                publish_status(STATUS_STEPPER_DONE);
            }
        } else {
            stop_time = 0;   // still moving — reset hold-off timer
        }
    }

    // ⑥ Spear servo slow sweep — 1° per SERVO_STEP_MS toward target (Doc 1)
    if (servo_settling) {
        if (servo_pos != servo_target) {
            if (millis() - servo_last_step_ms >= SERVO_STEP_MS) {
                servo_last_step_ms = millis();
                servo_pos += (servo_pos < servo_target) ? 1 : -1;
                setServoAngle(SPEAR_SERVO_CH, servo_pos);
            }
        } else {
            if (servo_cmd_time == 0) servo_cmd_time = millis();
            if (millis() - servo_cmd_time > SERVO_SETTLE_MS) {
                servo_settling = false;
                servo_cmd_time = 0;
                publish_status(STATUS_SERVO_DONE);
            }
        }
    }

    // ⑦ Drive watchdog — stop motors if /cmd_vel goes silent (Doc 1)
    if (!motors_stopped && (millis() - last_cmd_ms > CMD_TIMEOUT_MS)) {
        stop_motors();
    }

    // ⑧ Proximity sensor poll — publish ONLY on state change (Doc 1)
    if (millis() - last_sensor_poll >= SENSOR_POLL_MS) {
        last_sensor_poll = millis();
        bool detected = (digitalRead(SENSOR_PIN) == LOW);
        if (detected != last_sensor_state) {
            last_sensor_state  = detected;
            proximity_msg.data = detected;
            RCSOFTCHECK(rcl_publish(&proximity_pub, &proximity_msg, NULL));
        }
    }

    // // ⑨ joint_states publish @ ~20 Hz (Doc 2)
    // if (millis() - last_joint_pub > 50) {
    //     last_joint_pub = millis();
    //     publishJointStates();
    // }
}
